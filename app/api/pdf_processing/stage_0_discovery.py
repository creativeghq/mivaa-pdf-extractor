"""
Stage 0: Product Discovery

This module handles product discovery from PDF documents using AI models.
Implements two-stage discovery:
- Stage 0A: Index scan (first 50-100 pages)
- Stage 0B: Focused extraction (specific pages per product)
"""

import os
import logging
import tempfile
import aiofiles
from typing import Dict, Any, List, Optional
from datetime import datetime
import sentry_sdk

from app.utils.timeout_guard import with_timeout, ProgressiveTimeoutStrategy
from app.utils.circuit_breaker import CircuitBreaker, CircuitBreakerError
from app.utils.memory_monitor import memory_monitor
from app.schemas.jobs import ProcessingStage, PageProcessingStatus
from app.services.tracking.checkpoint_recovery_service import ProcessingStage as CheckpointStage

module_logger = logging.getLogger(__name__)



_CURRENCY_SYMBOLS = {"€": "EUR", "$": "USD", "£": "GBP"}


def offer_price_from_metadata(metadata: Any) -> "tuple[Optional[float], Optional[str]]":
    """The catalogue's printed price and its currency, or (None, None).

    A price without a stated currency is not recorded: the offer table defaults to EUR, and a
    price booked in the wrong currency is a valid number that nothing downstream can catch.
    """
    if not isinstance(metadata, dict):
        return None, None

    def _plain(value: Any) -> Any:
        return value.get("value") if isinstance(value, dict) else value

    raw, cur = _plain(metadata.get("supplier_price")), _plain(metadata.get("price_currency"))
    if raw is None or cur is None:
        return None, None
    currency = _CURRENCY_SYMBOLS.get(str(cur).strip(), str(cur).strip().upper())
    if len(currency) != 3 or not currency.isalpha():
        return None, None
    if str(raw).strip().startswith("-"):
        return None, None
    text = "".join(ch for ch in str(raw) if ch.isdigit() or ch in ".,")
    if not text or not any(ch.isdigit() for ch in text):
        return None, None
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        text = text.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in text:
        head, _, tail = text.rpartition(",")
        text = head.replace(",", "") + "." + tail if len(tail) <= 2 else text.replace(",", "")
    try:
        value = float(text)
    except ValueError:
        return None, None
    return (value, currency) if 0 < value < 1_000_000 else (None, None)


async def process_stage_0_discovery(
    file_content: bytes,
    document_id: str,
    workspace_id: str,
    job_id: str,
    filename: str,
    title: str,
    description: str,
    extract_categories: List[str],
    discovery_model: str,
    agent_prompt: str,
    enable_prompt_enhancement: bool,
    tracker: Any,
    checkpoint_recovery_service: Any,
    logger: Any,
    temp_pdf_path: Optional[str] = None,  # Optional existing temp path
    test_single_product: bool = False,  # 🧪 TEST MODE: Process only first product
    catalog_cache_key: Optional[str] = None,  # Stable cache key (see below)
    multi_brand: bool = False,
) -> Dict[str, Any]:
    """
    Stage 0: Product Discovery
    
    Discovers products and other entities (certificates, logos, specifications) from PDF.
    
    Args:
        file_content: PDF file bytes
        document_id: Unique document identifier
        workspace_id: Workspace identifier
        job_id: Job identifier for tracking
        filename: Original filename
        title: Document title
        description: Document description
        extract_categories: Categories to extract (products, certificates, logos, specifications)
        discovery_model: AI model to use (claude, gpt, haiku)
        agent_prompt: Custom prompt for discovery
        enable_prompt_enhancement: Whether to enhance prompts with context
        tracker: Job progress tracker
        checkpoint_recovery_service: Checkpoint service for recovery
        logger: Logger instance
        
    Returns:
        Dictionary containing:
        - catalog: Discovered catalog with products and entities
        - page_count: Total number of PDF pages
        - all_physical_pages: Set of physical page numbers (1-based) containing products
        - temp_pdf_path: Path to temporary PDF file (returned existing or new)
    """
    from app.services.discovery.product_discovery_service import ProductDiscoveryService
    from app.services.core.supabase_client import get_supabase_client

    logger.info("🔍 [STAGE 0] Product Discovery - Starting...")
    await tracker.update_stage(ProcessingStage.INITIALIZING, stage_name="product_discovery")

    # Initialize circuit breaker for AI API calls
    discovery_breaker = CircuitBreaker(
        name="ProductDiscovery",
        failure_threshold=3,
        timeout_seconds=120
    )

    # Log initial memory state
    mem_stats = memory_monitor.get_memory_stats()
    logger.info(f"💾 Initial memory: {mem_stats.used_mb:.1f} MB ({mem_stats.percent_used:.1f}%)")

    # Save PDF to temporary file for two-stage discovery (if not provided)
    pdf_resource_registered = False
    try:
        from app.utils.resource_manager import get_resource_manager
        resource_manager = get_resource_manager()

        if temp_pdf_path and os.path.exists(temp_pdf_path):
            logger.info(f"♻️ [STAGE 0] Reusing existing temp PDF: {temp_pdf_path}")
            # Ensure it's registered (though it should be by rag_routes)
            await resource_manager.register_resource(
                resource_id=f"temp_pdf_{document_id}",
                resource_type="file",
                path=temp_pdf_path,
                job_id=job_id,
                metadata={"document_id": document_id, "filename": filename}
            )
            pdf_resource_registered = True
        else:
            logger.info("🔧 [STAGE 0] Step 1/7: Creating temporary PDF file...")
            # Create temp file that persists during processing
            temp_fd, temp_pdf_path = tempfile.mkstemp(suffix='.pdf', prefix=f'{document_id}_')
            os.close(temp_fd)
            logger.info(f"✅ [STAGE 0] Temp file created: {temp_pdf_path}")

            logger.info(f"🔧 [STAGE 0] Step 2/7: Writing PDF bytes to temp file ({len(file_content)} bytes)...")
            async with aiofiles.open(temp_pdf_path, 'wb') as f:
                await f.write(file_content)
            
            # Register temp file with resource manager
            await resource_manager.register_resource(
                resource_id=f"temp_pdf_{document_id}",
                resource_type="file",
                path=temp_pdf_path,
                job_id=job_id,
                metadata={"document_id": document_id, "filename": filename}
            )
            pdf_resource_registered = True
            logger.info("✅ [STAGE 0] PDF registered with ResourceManager")

        # Mark as IN_USE
        await resource_manager.mark_in_use(f"temp_pdf_{document_id}", job_id)
        logger.info("✅ [STAGE 0] Resource marked as IN_USE")

        logger.info("🔧 [STAGE 0] Step 6/7: Analyzing PDF structure...")
        # 🚀 PROGRESSIVE TIMEOUT: Calculate timeout based on document size
        file_size_mb = len(file_content) / (1024 * 1024)
        logger.info(f"📊 File size: {file_size_mb:.1f} MB")

        # Quick page count check (fast, doesn't extract content)
        logger.info("🔧 Opening PDF with PyMuPDF to count pages...")
        import pymupdf
        quick_doc = pymupdf.open(temp_pdf_path)
        page_count = len(quick_doc)
        quick_doc.close()
        logger.info(f"✅ PDF opened successfully: {page_count} pages")

        # Calculate progressive timeout for PDF extraction
        pdf_extraction_timeout = ProgressiveTimeoutStrategy.calculate_pdf_extraction_timeout(
            page_count=page_count,
            file_size_mb=file_size_mb
        )
        logger.info(f"📊 Document: {page_count} pages, {file_size_mb:.1f} MB → timeout: {pdf_extraction_timeout:.0f}s")

        # Check memory pressure before PDF extraction
        logger.info("🔧 Checking memory pressure...")
        mem_before_extraction = memory_monitor.get_memory_stats()
        logger.info(f"💾 Memory before PDF extraction: {mem_before_extraction.used_mb:.1f} MB ({mem_before_extraction.percent_used:.1f}%)")

        # Wait for memory if pressure is high
        if mem_before_extraction.is_high_pressure:
            logger.warning("⚠️ High memory pressure detected, waiting for memory to free up...")
            await memory_monitor.wait_for_memory_available(
                required_mb=200,  # Need 200MB for PDF extraction
                max_wait_seconds=60,
                operation_name="PDF extraction"
            )
            logger.info("✅ Memory pressure resolved")

        # Full PDF text extraction is skipped. product_discovery_service extracts
        # text on-demand in batches (100K chars at a time), which is ~10× faster
        # than reading every page up front.
        logger.info(f"📄 Skipping full PDF extraction ({page_count} pages) — discovery service will extract on-demand")

        mem_after_extraction = memory_monitor.get_memory_stats()
        logger.info(f"💾 Memory after setup: {mem_after_extraction.used_mb:.1f} MB (no extraction yet)")

        supabase = get_supabase_client()
        try:
            supabase.client.table('processed_documents').upsert({
                "id": document_id,
                "workspace_id": workspace_id,
                "pdf_document_id": document_id,
                "content": "",
                "processing_status": "processing",
                "metadata": {
                    "filename": filename,
                    "file_size": len(file_content),
                    "page_count": page_count,
                },
            }).execute()
            logger.info(f"✅ Created processed_documents record for {document_id}")
        except Exception as e:
            logger.error(f"❌ CRITICAL: Failed to create processed_documents record: {e}")
            raise

        tracker.total_pages = page_count
        for page_num in range(1, page_count + 1):
            tracker.page_statuses[page_num] = PageProcessingStatus(
                page_number=page_num,
                stage=ProcessingStage.INITIALIZING,
                status="pending",
            )
        logger.info(f"✅ Tracker updated with {page_count} pages")

        logger.info("🔧 [STAGE 0] Step 7/7: Preparing product discovery...")
        # Run TWO-STAGE category-based discovery with prompt enhancement
        # Stage 0A: Index scan (first 50-100 pages)
        # Stage 0B: Focused extraction (specific pages per product)

        discovery_timeout = ProgressiveTimeoutStrategy.calculate_product_discovery_timeout(
            page_count=page_count,
            categories=extract_categories,
        )
        logger.info(f"📊 Product discovery: {page_count} pages, {len(extract_categories)} categories → timeout: {discovery_timeout:.0f}s")

        logger.info(f"🔧 Normalizing discovery model '{discovery_model}'...")
        #NORMALIZE: Map discovery_model to expected values
        # ProductDiscoveryService expects: "claude-vision", "claude", "gpt-vision", "gpt", "haiku-vision", "haiku"
        normalized_model = discovery_model.lower()

        # Audit #12 (finding 4): this used to normalise anything containing "gpt"
        # to "gpt-vision"/"gpt" — names ProductDiscoveryService accepted, validated
        # an OpenAI key for, and had no code path to execute. Vision is
        # Anthropic-only here, so those branches are gone; discovery now rejects a
        # GPT request loudly rather than running it on Claude and recording
        # "gpt-vision" as the model that did the work.
        if "gpt" in normalized_model or "openai" in normalized_model:
            raise ValueError(
                f"discovery_model {discovery_model!r} is not supported: product "
                f"discovery runs on Claude only."
            )

        # Keep vision suffix if present
        if normalized_model.endswith('-vision'):
            if "haiku" in normalized_model:
                normalized_model = "claude-haiku-vision"
            elif "claude" in normalized_model:
                normalized_model = "claude-vision"
        else:
            # Text-only models (legacy)
            if "claude" in normalized_model:
                normalized_model = "claude"
            elif "haiku" in normalized_model:
                normalized_model = "haiku"
            else:
                normalized_model = "claude-vision"  # Default to Claude Vision (fastest)

        logger.info(f"🤖 Discovery model normalized: '{discovery_model}' → '{normalized_model}'")

        logger.info("🔧 Checking memory pressure before discovery...")
        # Check memory before discovery
        await memory_monitor.check_memory_pressure()
        logger.info("✅ Memory check passed")

        logger.info(f"🔧 Initializing ProductDiscoveryService with model '{normalized_model}'...")
        discovery_service = ProductDiscoveryService(model=normalized_model)
        logger.info("✅ ProductDiscoveryService initialized")

        # ── RESUME OPTIMIZATION: skip Claude Vision call if catalog cached ──
        # When a job is auto-resumed (P1-2 startup hook), Stage 0 was already
        # done in the previous attempt. Re-running Claude Vision wastes ~$0.20
        # per resume on the same 71-page catalog. Cache the catalog JSON in
        # background_jobs.metadata.catalog_cache after first success and reuse
        # it here.
        catalog = None
        # SHA-256 the file content so the cache key is content-addressed.
        # Previous key (file_size only) hit stale cache on a truncated re-export
        # that happened to land at the same byte count. The 2026-05-23 audit
        # flagged this as a re-upload-collision risk.
        import hashlib as _hashlib
        # Prefer the caller-supplied stable key (hash of the ORIGINAL uploaded
        # PDF). The `file_content` here is the page-NUMBERED PDF, whose bytes are
        # not guaranteed deterministic across runs (PDF object order / embedded
        # timestamps), so hashing it produced a different key on every resume →
        # guaranteed cache miss → full re-discovery (~$0.20) re-run each time.
        _file_sha256 = catalog_cache_key or _hashlib.sha256(file_content).hexdigest()
        try:
            cache_resp = supabase.client.table('background_jobs') \
                .select('metadata') \
                .eq('id', job_id).single().execute()
            cached = ((cache_resp.data or {}).get('metadata') or {}).get('catalog_cache')
            # Hash-based match takes priority. Fall back to file_size for
            # legacy cache rows that pre-date the hash (still safer than
            # bypassing the cache entirely on every resume).
            _hash_match = bool(cached and cached.get('file_sha256') == _file_sha256)
            _legacy_size_match = bool(
                cached
                and cached.get('file_sha256') is None
                and cached.get('file_size') == len(file_content)
            )
            if _hash_match or _legacy_size_match:
                # ProductCatalog lives next to the discovery service, not
                # under app.schemas (the previous import path crashed silently
                # via the outer except, so the cache was effectively dead).
                from app.services.discovery.product_discovery_service import (
                    ProductCatalog, ProductInfo, CertificateInfo, LogoInfo,
                    SpecificationInfo,
                )
                try:
                    cdict = dict(cached.get('catalog') or {})
                    # Rehydrate nested dataclasses — `ProductCatalog(**cdict)`
                    # would otherwise leave `products` as a list[dict] and
                    # downstream code (`product.name`) would AttributeError.
                    cdict['products'] = [
                        ProductInfo(**p) if isinstance(p, dict) else p
                        for p in (cdict.get('products') or [])
                    ]
                    cdict['certificates'] = [
                        CertificateInfo(**c) if isinstance(c, dict) else c
                        for c in (cdict.get('certificates') or [])
                    ]
                    cdict['logos'] = [
                        LogoInfo(**l) if isinstance(l, dict) else l
                        for l in (cdict.get('logos') or [])
                    ]
                    cdict['specifications'] = [
                        SpecificationInfo(**s) if isinstance(s, dict) else s
                        for s in (cdict.get('specifications') or [])
                    ]
                    catalog = ProductCatalog(**cdict)
                    logger.info(
                        f"♻️  [STAGE 0] Resume optimization: reusing cached catalog "
                        f"({len(catalog.products)} products, ${cached.get('saved_cost_usd', '?')} saved)"
                    )
                except Exception as cache_load_err:
                    logger.warning(
                        f"⚠️ Cached catalog load failed ({cache_load_err}) — falling back to full discovery"
                    )
                    catalog = None
        except Exception as cache_lookup_err:
            logger.debug(f"Catalog cache lookup failed (non-fatal): {cache_lookup_err}")

        if catalog is None:
            logger.info("🚀 [STAGE 0] STARTING PRODUCT DISCOVERY (this may take several minutes)...")
            logger.info(f"   📄 Pages: {page_count}")
            logger.info(f"   📦 Categories: {', '.join(extract_categories)}")
            logger.info(f"   🤖 Model: {normalized_model}")
            logger.info(f"   ⏱️  Timeout: {discovery_timeout:.0f}s")

            # Telemetry (2026-05-23): emit stage_history "in_progress" so the
            # admin UI can show "Stage 0: discovering products" instead of
            # falling back to the previous stage name (warmup_completed) for
            # the duration of the 1-5min run. Also register a slow_op marker
            # so auto-recovery doesn't false-positive on large catalogs.
            _stage_0_slow_op_set = False
            if tracker is not None:
                try:
                    await tracker.set_slow_operation(
                        operation=f"stage_0_discovery:{page_count}_pages",
                        expected_max_seconds=max(300, int(discovery_timeout)),
                    )
                    _stage_0_slow_op_set = True
                except Exception as _slow_err:
                    logger.debug(f"   tracker.set_slow_operation failed (non-fatal): {_slow_err}")
            try:
                supabase.client.rpc(
                    'append_stage_history',
                    {
                        'p_job_id': job_id,
                        'p_event': {
                            'stage': 'stage_0_discovery',
                            'status': 'in_progress',
                            'data': {
                                'page_count': page_count,
                                'categories': extract_categories,
                                'discovery_model': normalized_model,
                                'timeout_seconds': int(discovery_timeout),
                            },
                            'started_at': datetime.utcnow().isoformat(),
                        },
                    }
                ).execute()
            except Exception as _hist_err:
                logger.debug(f"   append_stage_history failed (non-fatal): {_hist_err}")

            # Structure-first: feed discovery the PaddleOCR structural pass's
            # reading-order text (layout-ordered + multilingual) instead of raw
            # page.get_text(). The PaddleOCR pass runs before Stage 0, so its cache
            # is already populated. Falls back to None (the PyMuPDF text path
            # inside discover_products) only if the cache is somehow absent.
            try:
                from app.api.pdf_processing.stage_1_layout_precompute import (
                    build_page_text_from_layout_cache,
                )
                from app.services.core.supabase_client import get_supabase_client
                layout_pdf_text = build_page_text_from_layout_cache(
                    document_id, get_supabase_client(), logger
                )
                if layout_pdf_text:
                    logger.info(
                        f"   📝 [STAGE 0] Using PaddleOCR structural text for discovery "
                        f"({len(layout_pdf_text):,} chars)"
                    )
                else:
                    logger.info(
                        "   📝 [STAGE 0] No PaddleOCR cache text — discovery falls back to PyMuPDF text"
                    )
            except Exception as _layout_text_err:
                layout_pdf_text = None
                logger.debug(f"   PaddleOCR text build failed (non-fatal): {_layout_text_err}")

            try:
                catalog = await discovery_breaker.call(
                    lambda: with_timeout(
                        discovery_service.discover_products(
                            pdf_content=file_content,
                            pdf_text=layout_pdf_text,
                            total_pages=page_count,
                            categories=extract_categories,
                            agent_prompt=agent_prompt,
                            workspace_id=workspace_id,
                            enable_prompt_enhancement=enable_prompt_enhancement,
                            job_id=job_id,
                            pdf_path=temp_pdf_path,
                            tracker=tracker,
                        ),
                        timeout_seconds=discovery_timeout,
                        operation_name="Product discovery (Stage 0A + 0B)",
                    )
                )
                _disc_status = getattr(catalog, "discovery_status", "ok") or "ok"
                if _disc_status != "ok":
                    logger.error(
                        f"❌ [STAGE 0] Discovery degraded ({_disc_status}): "
                        f"{getattr(catalog, 'discovery_error', None)}"
                    )
                    try:
                        supabase.client.rpc('merge_background_job_metadata', {
                            'p_job_id': job_id,
                            'p_metadata': {
                                'discovery_status': _disc_status,
                                'discovery_error': getattr(catalog, 'discovery_error', None),
                                'discovery_coverage': getattr(catalog, 'discovery_coverage', None) or {},
                            },
                        }).execute()
                    except Exception as _marker_err:
                        logger.warning(f"   discovery_status marker write failed: {_marker_err}")
                    if not catalog.products:
                        # Zero products with no verdict must fail, never end as zero_entities_discovered.
                        raise RuntimeError(
                            f"Product discovery could not reach a verdict ({_disc_status}): "
                            f"{getattr(catalog, 'discovery_error', None)}"
                        )
                logger.info("✅ [STAGE 0] DISCOVERY COMPLETED SUCCESSFULLY")

                # Persist catalog for resume reuse (best-effort).
                # `ProductCatalog` is a @dataclass so it has neither
                # `model_dump()` (Pydantic v2) nor `.dict()` (Pydantic v1).
                # Use `dataclasses.asdict` first; fall back to the Pydantic
                # methods only if a future refactor switches the type.
                try:
                    import dataclasses as _dc
                    if _dc.is_dataclass(catalog):
                        catalog_dict = _dc.asdict(catalog)
                    elif hasattr(catalog, 'model_dump'):
                        catalog_dict = catalog.model_dump()
                    else:
                        catalog_dict = catalog.dict()
                    supabase.client.rpc(
                        'merge_background_job_metadata',
                        {
                            'p_job_id': job_id,
                            'p_metadata': {
                                'catalog_cache': {
                                    'cached_at': datetime.utcnow().isoformat(),
                                    'file_size': len(file_content),
                                    'file_sha256': _file_sha256,
                                    'catalog': catalog_dict,
                                }
                            },
                        }
                    ).execute()
                    logger.info("   💾 Catalog cached for potential resume")
                except Exception as cache_save_err:
                    logger.debug(f"Catalog cache save failed (non-fatal): {cache_save_err}")

            except CircuitBreakerError as cb_error:
                logger.error(f"❌ Product discovery failed (circuit breaker OPEN): {cb_error}")
                sentry_sdk.capture_exception(cb_error)
                raise Exception(f"Product discovery service unavailable: {cb_error}")

        # Log memory after discovery
        mem_after = memory_monitor.get_memory_stats()
        logger.info(f"💾 Memory after discovery: {mem_after.used_mb:.1f} MB ({mem_after.percent_used:.1f}%)")

    except Exception as discovery_error:
        # Capture exception in Sentry
        sentry_sdk.capture_exception(discovery_error)
        # Telemetry: emit Stage 0 "failed" event + clear slow_op before
        # re-raising so the audit log shows where the job died.
        if tracker is not None and locals().get('_stage_0_slow_op_set'):
            try:
                await tracker.clear_slow_operation(
                    operation=f"stage_0_discovery:{page_count}_pages"
                )
            except Exception:
                pass
        try:
            supabase.client.rpc(
                'append_stage_history',
                {
                    'p_job_id': job_id,
                    'p_event': {
                        'stage': 'stage_0_discovery',
                        'status': 'failed',
                        'data': {
                            'error': str(discovery_error)[:1000],
                            'error_type': type(discovery_error).__name__,
                        },
                        'failed_at': datetime.utcnow().isoformat(),
                    },
                }
            ).execute()
        except Exception:
            pass
        # Re-raise discovery errors to be handled by outer exception handler
        raise discovery_error

    # ============================================================
    # MONITORING: Track Stage 0 metrics
    # ============================================================
    products_discovered = len(catalog.products)
    certificates_discovered = len(catalog.certificates) if "certificates" in extract_categories else 0
    logos_discovered = len(catalog.logos) if "logos" in extract_categories else 0
    specifications_discovered = len(catalog.specifications) if "specifications" in extract_categories else 0
    total_entities = products_discovered + certificates_discovered + logos_discovered + specifications_discovered

    # Calculate processing time
    discovery_time_ms = catalog.processing_time_ms

    logger.info("✅ [STAGE 0] Discovery Complete:")
    logger.info(f"   Categories: {', '.join(extract_categories)}")
    logger.info(f"   Products: {products_discovered}")
    if "certificates" in extract_categories:
        logger.info(f"   Certificates: {certificates_discovered}")
    if "logos" in extract_categories:
        logger.info(f"   Logos: {logos_discovered}")
    if "specifications" in extract_categories:
        logger.info(f"   Specifications: {specifications_discovered}")
    logger.info(f"   Total Entities: {total_entities}")
    logger.info(f"   Confidence: {catalog.confidence_score:.2f}")
    logger.info(f"   Processing Time: {discovery_time_ms:.0f}ms")
    logger.info(f"   Model Used: {catalog.model_used}")

    # Update tracker with comprehensive metadata
    tracker.products_created = products_discovered

    # Stage 0 progress: 0% → 10% (fixed when complete)
    await tracker.update_stage(
        ProcessingStage.INITIALIZING,
        stage_name="product_discovery",
        progress_percentage=10
    )

    await tracker._sync_to_database(stage="product_discovery")

    logger.info(f"📊 Progress updated: 10% (Stage 0 complete - {products_discovered} products discovered)")

    # Save discovered entities to document_entities table
    entity_ids = []
    if any(cat in extract_categories for cat in ["certificates", "logos", "specifications"]):
        try:
            from app.services.discovery.document_entity_service import DocumentEntityService, DocumentEntity
            from app.database import get_supabase_client

            supabase_client = get_supabase_client()
            entity_service = DocumentEntityService(supabase_client)

            # Convert discovered entities to DocumentEntity objects
            entities_to_save = []

            # Certificates
            if "certificates" in extract_categories and catalog.certificates:
                for cert in catalog.certificates:
                    entity = DocumentEntity(
                        entity_type="certificate",
                        name=cert.name,
                        page_range=cert.page_range,
                        description=f"{cert.certificate_type or 'Certificate'} issued by {cert.issuer or 'Unknown'}",
                        metadata={
                            "certificate_type": cert.certificate_type,
                            "issuer": cert.issuer,
                            "issue_date": cert.issue_date,
                            "expiry_date": cert.expiry_date,
                            "standards": cert.standards or [],
                            "confidence": cert.confidence
                        }
                    )
                    entities_to_save.append(entity)

            # Logos
            if "logos" in extract_categories and catalog.logos:
                for logo in catalog.logos:
                    entity = DocumentEntity(
                        entity_type="logo",
                        name=logo.name,
                        page_range=logo.page_range,
                        description=logo.description,
                        metadata={
                            "logo_type": logo.logo_type,
                            "confidence": logo.confidence
                        }
                    )
                    entities_to_save.append(entity)

            # Specifications
            if "specifications" in extract_categories and catalog.specifications:
                for spec in catalog.specifications:
                    entity = DocumentEntity(
                        entity_type="specification",
                        name=spec.name,
                        page_range=spec.page_range,
                        description=spec.description,
                        metadata={
                            "spec_type": spec.spec_type,
                            "confidence": spec.confidence
                        }
                    )
                    entities_to_save.append(entity)

            # Save all entities
            if entities_to_save:
                entity_ids = await entity_service.save_entities(
                    entities=entities_to_save,
                    source_document_id=document_id,
                    workspace_id=workspace_id
                )
                logger.info(f"✅ Saved {len(entity_ids)} entities to document_entities table")

        except Exception as entity_error:
            logger.error(f"⚠️ Failed to save entities (continuing): {entity_error}")
            sentry_sdk.capture_exception(entity_error)
            # Don't fail the entire process if entity saving fails

    # Create PRODUCTS_DETECTED checkpoint (now includes all categories)
    checkpoint_data = {
        "document_id": document_id,
        "categories": extract_categories,
        "products_detected": len(catalog.products),
        "product_names": [p.name for p in catalog.products],
        "total_pages": page_count,
        "entity_ids": entity_ids  # Store entity IDs for later stages
    }

    # Add other categories if discovered
    if "certificates" in extract_categories:
        checkpoint_data["certificates_detected"] = len(catalog.certificates)
        checkpoint_data["certificate_names"] = [c.name for c in catalog.certificates]
    if "logos" in extract_categories:
        checkpoint_data["logos_detected"] = len(catalog.logos)
        checkpoint_data["logo_names"] = [l.name for l in catalog.logos]
    if "specifications" in extract_categories:
        checkpoint_data["specifications_detected"] = len(catalog.specifications)
        checkpoint_data["specification_names"] = [s.name for s in catalog.specifications]

    await checkpoint_recovery_service.create_checkpoint(
        job_id=job_id,
        stage=CheckpointStage.PRODUCTS_DETECTED,
        data=checkpoint_data,
        metadata={
            "confidence_score": catalog.confidence_score,
            "discovery_model": discovery_model,
            # NEW: Add comprehensive metrics to checkpoint
            "products_discovered": products_discovered,
            "certificates_discovered": certificates_discovered,
            "logos_discovered": logos_discovered,
            "specifications_discovered": specifications_discovered,
            "total_entities": total_entities,
            "processing_time_ms": discovery_time_ms,
            "model_used": catalog.model_used
        }
    )
    logger.info(f"✅ Created PRODUCTS_DETECTED checkpoint for job {job_id}")

    # Telemetry (2026-05-23): emit Stage 0 "completed" + clear slow_op marker.
    # See "in_progress" emit + set_slow_operation above for context.
    # IMPORTANT: only emit when we actually ran discovery this call. The
    # cached-catalog path (catalog loaded from background_jobs.metadata) did
    # NOT emit "in_progress" and did NOT set _stage_0_slow_op_set, so emitting
    # "completed" would create an orphan event in stage_history every resume.
    _did_run_discovery_this_call = locals().get('_stage_0_slow_op_set', False)
    if tracker is not None and _did_run_discovery_this_call:
        try:
            await tracker.clear_slow_operation(
                operation=f"stage_0_discovery:{page_count}_pages"
            )
        except Exception as _clear_err:
            logger.debug(f"   tracker.clear_slow_operation failed (non-fatal): {_clear_err}")
    if _did_run_discovery_this_call:
        try:
            supabase.client.rpc(
                'append_stage_history',
                {
                    'p_job_id': job_id,
                    'p_event': {
                        'stage': 'stage_0_discovery',
                        'status': 'completed',
                        'data': {
                            'products_discovered': products_discovered,
                            'certificates_discovered': certificates_discovered,
                            'logos_discovered': logos_discovered,
                            'specifications_discovered': specifications_discovered,
                            'total_entities': total_entities,
                            'duration_ms': int(discovery_time_ms),
                            'model_used': catalog.model_used,
                        },
                        'completed_at': datetime.utcnow().isoformat(),
                    },
                }
            ).execute()
        except Exception as _hist_err:
            logger.debug(f"   append_stage_history completed failed (non-fatal): {_hist_err}")

    # Review gate (#513): park before any product, chunk or embedding exists; the approved
    # edits land in catalog_cache, which the resumed run reads back above.
    _job_meta = ((supabase.client.table('background_jobs').select('metadata').eq('id', job_id).single().execute().data
                  or {}).get('metadata') or {})
    _review = _job_meta.get('discovery_review') or {}
    if catalog.products and not _review.get('approved_at'):
        from app.services.discovery.discovery_dedupe import dedupe_discovered
        from app.services.integrations.billing_principal import billing_principal
        _dedupe = await dedupe_discovered(
            catalog.products, reviewed=bool(_job_meta.get('review_discovery')),
            exclude_names=(_job_meta.get('recipe') or {}).get('exclude_names') or [], job_id=job_id,
            user_id=billing_principal(supabase.client, workspace_id, document_id), workspace_id=workspace_id)
        supabase.client.rpc('merge_background_job_metadata', {'p_job_id': job_id, 'p_metadata': {'discovery_dedupe': _dedupe}}).execute()
    if _job_meta.get('review_discovery') and not _review.get('approved_at'):
        import dataclasses as _dc
        from app.services.discovery.discovery_review import review_rows
        _rows_for_review = review_rows([_dc.asdict(p) if _dc.is_dataclass(p) else dict(p) for p in catalog.products])
        supabase.client.rpc('merge_background_job_metadata', {'p_job_id': job_id, 'p_metadata': {'discovery_review': {
            'status': 'awaiting', 'requested_at': datetime.utcnow().isoformat(), 'products': _rows_for_review,
        }}}).execute()
        logger.info(f"⏸️  [STAGE 0] Review gate: {len(_rows_for_review)} discovered product(s) wait for approval")
        return {"awaiting_review": True, "catalog": catalog, "page_count": page_count, "file_size_mb": file_size_mb,
                "temp_pdf_path": temp_pdf_path, "products_discovered": len(_rows_for_review)}
    from app.services.discovery.discovery_review import product_limit as _product_limit
    _limit = _product_limit(_job_meta.get('product_limit'))
    if _limit and len(catalog.products) > _limit:
        logger.info(f"🧪 [STAGE 0] Dry run: keeping the first {_limit} of {len(catalog.products)} discovered products")
        catalog.products = catalog.products[:_limit]

    # ✅ CREATE PRODUCTS IN DATABASE IMMEDIATELY AFTER DISCOVERY
    # This creates the actual product records so all subsequent stages just update them
    if catalog.products:
        from app.services.tracking.product_progress_tracker import ProductProgressTracker
        from app.api.pdf_processing.stage_4_products import create_single_product

        # 🧪 TEST MODE: Only create first product in DB if test_single_product=True
        if test_single_product:
            logger.warning("=" * 80)
            logger.warning("🧪 TEST MODE ENABLED: Creating ONLY the first product in database")
            logger.warning("   This is for testing/debugging purposes only")
            logger.warning("   Set test_single_product=False to create all products")
            logger.warning("=" * 80)
            products_to_create = catalog.products[:1]  # Only first product
        else:
            products_to_create = catalog.products  # All products

        product_tracker = ProductProgressTracker(job_id=job_id)
        logger.info(f"🏭 Creating {len(products_to_create)} products in database (discovered: {len(catalog.products)})...")

        # ── IDEMPOTENCY: avoid duplicate products on resume ─────────────────
        # When a job is auto-resumed (P1-2 startup hook), Stage 0 re-runs
        # discovery and re-enters this loop. Without this check, every resume
        # creates an additional N copies of the same N products (22 rows for
        # 11 distinct products after one resume, 33 after two, etc).
        def _idem_key(name: str, page_range) -> str:
            nm = (name or '').strip().lower()
            try:
                first_page = int(page_range[0]) if page_range else None
            except (TypeError, IndexError, ValueError):
                first_page = None
            return f"{nm}::{first_page}" if first_page is not None else nm

        existing_by_name: Dict[str, str] = {}
        # Products that exist but carry NO usable text vector. The reuse branch below
        # skips creation for them (creating again would duplicate the product), so
        # without this set their text_embedding_1024 stays NULL FOREVER — invisible to
        # vector search — and the embedding_failure marker written at create time is
        # never read by anything. Reuse the row, repair the vector.
        needs_reembed: Dict[str, Dict[str, Any]] = {}
        try:
            existing_resp = supabase.client.table('products') \
                .select('id, name, description, metadata, text_embedding_1024') \
                .eq('source_document_id', document_id) \
                .execute()
            for row in (existing_resp.data or []):
                meta = row.get('metadata') or {}
                # Stage 0 stamps page_range into metadata at create time
                # (stage_4_products.create_single_product reads page_range from the
                # ProductInfo dataclass). Read it back here for stable keying.
                pr = meta.get('page_range') or meta.get('product_pages') or []
                key = _idem_key(row.get('name') or '', pr)
                if key and key not in existing_by_name:
                    existing_by_name[key] = row['id']
                    if row.get('text_embedding_1024') is None or meta.get('embedding_failure'):
                        needs_reembed[row['id']] = row
            if needs_reembed:
                logger.warning(
                    f"⚠️ {len(needs_reembed)} existing product(s) for document {document_id} "
                    f"have no text embedding — will re-embed on reuse instead of skipping"
                )
            if existing_by_name:
                logger.info(
                    f"♻️  Stage 0 idempotency: found {len(existing_by_name)} "
                    f"existing product(s) for document {document_id} — will reuse"
                )
        except Exception as e:
            logger.warning(f"⚠️ Could not query existing products for idempotency: {e}")

        product_db_ids = []  # Store created/reused product IDs
        supplier_offers_recorded = 0

        # Materials quota (#214): resolve the workspace's remaining new-material
        # allowance once (-1 = unlimited). New rows consume it; reused rows pass.
        # The enforce_material_quota DB trigger stays the hard boundary — this
        # pre-flight only avoids burning tracker rows + LLM spend on products
        # whose insert would be refused.
        from app.services.products.material_quota import (
            MaterialQuotaExceeded,
            material_quota_remaining_sync,
        )
        quota_remaining = material_quota_remaining_sync(supabase.client, workspace_id)
        quota_skipped: List[str] = []
        # All or nothing: a catalog is never half-ingested, and nothing past discovery is paid for.
        new_product_count = sum(
            1 for p in products_to_create
            if existing_by_name.get(_idem_key(p.name, p.page_range)) is None
        )
        if quota_remaining >= 0 and new_product_count > quota_remaining:
            raise MaterialQuotaExceeded(
                f"quota_exceeded: this catalog has {new_product_count} new products but workspace "
                f"{workspace_id} can add {quota_remaining} more on its plan. Nothing was created. "
                f"Raise the plan's materials limit, or upload a catalog with fewer products."
            )

        for i, product in enumerate(products_to_create, start=1):
            try:
                # Generate product_id (same format as in product_processor.py)
                product_id = f"product_{i}_{product.name.replace(' ', '_')}"

                # Idempotency lookup FIRST so the quota skip below can tell a new
                # row (consumes allowance) from a resume-reuse (adds nothing).
                lookup_key = _idem_key(product.name, product.page_range)
                existing_id = existing_by_name.get(lookup_key)

                if existing_id is None and quota_remaining == 0:
                    quota_skipped.append(product.name)
                    logger.error(
                        f"   ⛔ [{i}/{len(catalog.products)}] quota_exceeded: skipping "
                        f"'{product.name}' — materials plan limit reached"
                    )
                    continue

                # 1. Initialize product_progress tracking
                await product_tracker.initialize_product(
                    product_id=product_id,
                    product_name=product.name,
                    product_index=i,
                    metadata={
                        "page_range": product.page_range,
                        "confidence": product.confidence,
                        "description": product.description
                    }
                )

                # 2. Create product in database — OR reuse existing one from
                #    a previous attempt if this is an auto-resume.
                if existing_id:
                    product_db_id = existing_id
                    product_db_ids.append(product_db_id)
                    logger.info(
                        f"   ♻️  [{i}/{len(catalog.products)}] Reusing existing product: "
                        f"{product.name} (DB ID: {product_db_id})"
                    )
                    # Repair-on-reuse. The row is kept (recreating it would duplicate
                    # the product), but a NULL text_embedding_1024 is not something a
                    # resume should carry forward silently — the flagging code that
                    # exists to recover it lives in the create branch, which a resume
                    # never reaches again.
                    _broken = needs_reembed.pop(product_db_id, None)
                    if _broken is not None:
                        try:
                            from app.api.pdf_processing.stage_4_products import reembed_product_text
                            _ok = await reembed_product_text(
                                supabase=supabase,
                                document_id=document_id,
                                product_id=product_db_id,
                                name=_broken.get('name') or product.name,
                                description=_broken.get('description'),
                                metadata=_broken.get('metadata') or {},
                                known_spec_fields=[],
                                logger=logger,
                            )
                            if _ok:
                                logger.info(
                                    f"   🧠 Re-embedded reused product {product.name} "
                                    f"(DB ID: {product_db_id}) — was NULL"
                                )
                                # Clear the stale failure marker so the backfill cron
                                # stops targeting a row that is now healthy.
                                _m = dict(_broken.get('metadata') or {})
                                if _m.pop('embedding_failure', None) is not None:
                                    supabase.client.table('products') \
                                        .update({'metadata': _m}) \
                                        .eq('id', product_db_id).execute()
                            else:
                                logger.error(
                                    f"   ❌ Re-embed on reuse FAILED for {product.name} "
                                    f"(DB ID: {product_db_id}) — stays flagged for backfill"
                                )
                        except Exception as _re_err:
                            logger.error(
                                f"   ❌ Re-embed on reuse errored for {product.name}: {_re_err}"
                            )
                else:
                    logger.info(f"   🏭 [{i}/{len(catalog.products)}] Creating product in DB: {product.name}")
                    product_creation_result = await create_single_product(
                        product=product,
                        document_id=document_id,
                        workspace_id=workspace_id,
                        job_id=job_id,
                        catalog=catalog,
                        supabase=supabase,
                        logger=logger,
                        multi_brand=multi_brand,
                    )

                    product_db_id = product_creation_result.get('product_id')
                    product_db_ids.append(product_db_id)
                    # Cache so a duplicate name later in the same loop also
                    # collapses (defensive — Stage 0 dedupes already).
                    existing_by_name[lookup_key] = product_db_id
                    if (product_db_id and quota_remaining > 0
                            and not product_creation_result.get('deduplicated')):
                        quota_remaining -= 1

                    # Audit fix #15 reader half: create_single_product surfaces
                    # `embedding_failed=True` when Voyage retries are exhausted
                    # or the row landed with text_embedding_1024=NULL.
                    if product_creation_result.get('embedding_failed'):
                        logger.error(
                            f"   ❌ [{i}/{len(catalog.products)}] Product {product.name} "
                            f"(DB ID: {product_db_id}) created with embedding_failed=True — "
                            f"text_embedding_1024 is NULL; flagged for backfill"
                        )
                        try:
                            existing_meta_resp = supabase.client.table('products')\
                                .select('metadata')\
                                .eq('id', product_db_id)\
                                .maybe_single()\
                                .execute()
                            existing_meta = (existing_meta_resp.data or {}).get('metadata') or {}
                            existing_meta['embedding_failure'] = {
                                'failed_at': datetime.utcnow().isoformat(),
                                'stage': 'stage_0_discovery',
                                'reason': 'voyage_retries_exhausted_or_dim_mismatch',
                                'document_id': document_id,
                                'job_id': job_id,
                            }
                            supabase.client.table('products')\
                                .update({'metadata': existing_meta})\
                                .eq('id', product_db_id)\
                                .execute()
                        except Exception as mark_err:
                            logger.warning(
                                f"   ⚠️ Could not mark product {product_db_id} as "
                                f"embedding-failed (non-fatal): {mark_err}"
                            )
                        try:
                            sentry_sdk.capture_message(
                                f"Product embedding failed: {product.name} ({product_db_id})",
                                level="error",
                            )
                        except Exception:
                            pass
                    logger.info(f"   ✅ [{i}/{len(catalog.products)}] Created product: {product.name} (DB ID: {product_db_id})")

                # A multi-brand catalog's main company is the DISTRIBUTOR: it supplies the
                # product, it is not the brand.
                if multi_brand and catalog.catalog_factory and product_db_id:
                    try:
                        stored = supabase.client.table('products').select('metadata').eq('id', product_db_id).limit(1).execute()
                        cost, currency = offer_price_from_metadata(((stored.data or [{}])[0] or {}).get('metadata'))
                        supabase.client.rpc('record_catalog_supplier_offer', {
                            'p_workspace_id': workspace_id,
                            'p_product_id': product_db_id,
                            'p_supplier_name': catalog.catalog_factory,
                            'p_cost': cost,
                            'p_currency': currency,
                        }).execute()
                        supplier_offers_recorded += 1
                    except Exception as offer_err:
                        logger.error(f"   ❌ Could not record {catalog.catalog_factory!r} as supplier of {product.name}: {offer_err}")
                        sentry_sdk.capture_exception(offer_err)

                # 3. Update product_progress with DB ID
                await product_tracker.update_product_metadata(
                    product_id=product_id,
                    metadata={"product_db_id": product_db_id}
                )

            except Exception as e:
                logger.error(f"   ❌ Failed to create product {product.name}: {e}")
                sentry_sdk.capture_exception(e)
                # Continue with other products even if one fails

        if quota_skipped:
            logger.error(
                f"⛔ quota_exceeded: {len(quota_skipped)} product(s) skipped — materials "
                f"plan limit reached for workspace {workspace_id}: "
                f"{', '.join(quota_skipped[:10])}{'…' if len(quota_skipped) > 10 else ''}"
            )
        logger.info(f"✅ {len(product_db_ids)} products ready (created or reused) in database")

        # Store product DB IDs in checkpoint for later stages
        checkpoint_data["product_db_ids"] = product_db_ids
        try:
            from app.services.discovery.site_manifest import build_manifest
            checkpoint_data["site_manifest"] = await build_manifest(document_id, workspace_id, None, list(product_db_ids))
            from app.services.discovery.site_manifest import report_site_only_series
            await report_site_only_series(supabase.client, document_id, workspace_id, job_id)
        except Exception as manifest_error:  # noqa: BLE001 - the PDF path never depends on the site
            logger.warning(f"⚠️ Site manifest could not be built: {manifest_error}")
            checkpoint_data["site_manifest"] = {"error": str(manifest_error)[:300]}
        # Explicit failure marker (#214): downstream/monitoring can tell "quota
        # clamped this catalog" apart from "the catalog only had N products".
        checkpoint_data["products_skipped_quota"] = len(quota_skipped)
        checkpoint_data["supplier_offers_recorded"] = supplier_offers_recorded

    # ============================================================
    # RETURN DATA: Include comprehensive metrics
    # ============================================================
    return {
        "catalog": catalog,
        "page_count": page_count,
        "file_size_mb": file_size_mb,
        "temp_pdf_path": temp_pdf_path,
        # NEW: Return Stage 0 metrics
        "products_discovered": products_discovered,
        "certificates_discovered": certificates_discovered,
        "logos_discovered": logos_discovered,
        "specifications_discovered": specifications_discovered,
        "total_entities": total_entities,
        "discovery_time_ms": discovery_time_ms,
        "discovery_model": catalog.model_used,
        "confidence_score": catalog.confidence_score
    }


