"""
Metadata Consolidation Service

Consolidates metadata from AI text extraction and catalog factory defaults. Facts read off
product images come from the stage-4 vision rollup, not from here.

This service implements Stage 4 metadata consolidation.
"""

import logging
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class MetadataConsolidationService:
    """
    Service for consolidating metadata from multiple sources.
    Implements priority-based merging with confidence tracking.
    """

    def __init__(self):
        pass

    def consolidate_metadata(
        self,
        ai_metadata: Optional[Dict[str, Any]] = None,
        factory_defaults: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Consolidate metadata: AI text extraction wins over factory defaults.

        Args:
            ai_metadata: Metadata from AI text extraction
            factory_defaults: Default metadata from catalog

        Returns:
            Consolidated metadata with source tracking
        """
        try:
            logger.info("🔄 Consolidating metadata from multiple sources")

            consolidated = {}
            extraction_metadata = {}

            # Start with factory defaults (lowest priority)
            if factory_defaults:
                for key, value in factory_defaults.items():
                    if value is not None:
                        consolidated[key] = value
                        extraction_metadata[key] = {
                            "source": "factory_default",
                            "confidence": 0.5
                        }

            # Merge AI text extraction (highest priority)
            if ai_metadata:
                for key, value in ai_metadata.items():
                    if value is not None and value != "":
                        # Special handling for color/colors field
                        if key in ["color", "colors"]:
                            # One canonical `color`: the registry canonicalizes `color`, so a
                            # `colors` key would never reach the colour facet.
                            incoming = value if isinstance(value, list) else [value]
                            ai_owned = extraction_metadata.get("color", {}).get("source") == "ai_text_extraction"
                            current = consolidated.get("color") if ai_owned else None
                            merged = list(current) if isinstance(current, list) else (
                                [current] if current not in (None, "") else [])
                            for item in incoming:
                                if item not in (None, "") and item not in merged:
                                    merged.append(item)
                            consolidated["color"] = merged

                            extraction_metadata["color"] = {
                                "source": "ai_text_extraction",
                                "confidence": 0.95
                            }

                        else:
                            # AI text extraction always wins (highest confidence)
                            consolidated[key] = value
                            extraction_metadata[key] = {
                                "source": "ai_text_extraction",
                                "confidence": 0.95
                            }

            # Add extraction metadata to track sources
            consolidated['_extraction_metadata'] = extraction_metadata
            consolidated['_consolidation_timestamp'] = datetime.utcnow().isoformat()

            if "color" in consolidated:
                logger.info(f"🎨 Color consolidation: color={consolidated['color']}")

            logger.info(f"✅ Consolidated {len(consolidated)} metadata fields from {self._count_sources(extraction_metadata)} sources")
            return consolidated

        except Exception as e:
            logger.error(f"❌ Failed to consolidate metadata: {e}")
            return ai_metadata or factory_defaults or {}

    def _count_sources(self, extraction_metadata: Dict[str, Any]) -> int:
        """Count unique sources in extraction metadata."""
        sources = set()
        for field_meta in extraction_metadata.values():
            if isinstance(field_meta, dict) and 'source' in field_meta:
                sources.add(field_meta['source'])
        return len(sources)

    def merge_with_priority(
        self,
        existing_metadata: Dict[str, Any],
        new_metadata: Dict[str, Any],
        source: str,
        confidence: float = 0.8
    ) -> Dict[str, Any]:
        """
        Merge new metadata into existing metadata with priority tracking.

        Args:
            existing_metadata: Current metadata
            new_metadata: New metadata to merge
            source: Source of new metadata
            confidence: Confidence score for new metadata

        Returns:
            Merged metadata
        """
        merged = existing_metadata.copy()
        extraction_meta = merged.get('_extraction_metadata', {})

        for key, value in new_metadata.items():
            if value is not None and value != "":
                existing_confidence = extraction_meta.get(key, {}).get('confidence', 0.0)
                
                if confidence >= existing_confidence:
                    merged[key] = value
                    extraction_meta[key] = {
                        "source": source,
                        "confidence": confidence
                    }

        merged['_extraction_metadata'] = extraction_meta
        return merged

