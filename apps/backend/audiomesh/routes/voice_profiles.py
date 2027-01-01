"""Voice profile endpoints extracted from the voices router."""
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, status

from ..models.schemas import (
    ErrorResponse,
    VoiceProfile,
    VoiceProfileApplyRequest,
    VoiceProfileRequest,
    VoiceProfileResponse,
)
from ..services.voice_manager import voice_manager

router = APIRouter(prefix="/api/v1/voices", tags=["voice-profiles"])

@router.get(
    "/{voice_id}/profile",
    response_model=VoiceProfileResponse,
    responses={
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def get_voice_profile(voice_id: str) -> VoiceProfileResponse:
    """
    Get voice profile.

    Args:
        voice_id: Voice identifier

    Returns:
        Voice profile response
    """
    try:
        from ..models.voice_storage import voice_storage

        # Check if voice exists
        voice_data = voice_manager.get_voice(voice_id)
        if not voice_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Voice '{voice_id}' not found",
            )

        # Get profile
        profile_data = voice_storage.get_voice_profile(voice_id)

        if not profile_data:
            return VoiceProfileResponse(
                success=True,
                message="No profile found for this voice",
                profile=None,
            )

        # Parse timestamps if present
        created_at = profile_data.get("created_at")
        updated_at = profile_data.get("updated_at")

        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                created_at = None

        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                updated_at = None

        profile = VoiceProfile(
            cadence=profile_data.get("cadence"),
            tone=profile_data.get("tone"),
            vocabulary_style=profile_data.get("vocabulary_style"),
            sentence_structure=profile_data.get("sentence_structure"),
            unique_phrases=profile_data.get("unique_phrases", []),
            keywords=profile_data.get("keywords", []),
            profile_text=profile_data.get("profile_text"),
            created_at=created_at,
            updated_at=updated_at,
        )

        return VoiceProfileResponse(
            success=True,
            message="Profile retrieved successfully",
            profile=profile,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get voice profile: {str(e)}",
        ) from e


@router.put(
    "/{voice_id}/profile",
    response_model=VoiceProfileResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def apply_voice_profile(
    voice_id: str,
    request: VoiceProfileApplyRequest,
) -> VoiceProfileResponse:
    """
    Apply a provided VoiceProfile payload to a voice.

    This supports both custom voices and default voices.
    """
    try:
        # Ensure voice exists (default voices are valid here too)
        voice_data = voice_manager.get_voice(voice_id)
        if not voice_data:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Voice '{voice_id}' not found")

        from ..models.voice_storage import voice_storage

        profile_payload = request.model_dump()
        voice_storage.update_voice_profile(voice_id, profile_payload)

        profile_data = voice_storage.get_voice_profile(voice_id)
        if not profile_data:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Profile applied but no profile data available",
            )

        created_at = profile_data.get("created_at")
        updated_at = profile_data.get("updated_at")
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                created_at = None
        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                updated_at = None

        profile = VoiceProfile(
            cadence=profile_data.get("cadence"),
            tone=profile_data.get("tone"),
            vocabulary_style=profile_data.get("vocabulary_style"),
            sentence_structure=profile_data.get("sentence_structure"),
            unique_phrases=profile_data.get("unique_phrases", []),
            keywords=profile_data.get("keywords", []),
            profile_text=profile_data.get("profile_text"),
            created_at=created_at,
            updated_at=updated_at,
        )

        return VoiceProfileResponse(success=True, message="Profile applied successfully", profile=profile)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to apply profile: {str(e)}",
        ) from e


@router.post(
    "/{voice_id}/profile",
    response_model=VoiceProfileResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def create_or_update_voice_profile(
    voice_id: str,
    request: VoiceProfileRequest,
) -> VoiceProfileResponse:
    """
    Create or update voice profile with optional keywords.

    Args:
        voice_id: Voice identifier
        request: Profile request with optional keywords

    Returns:
        Voice profile response
    """
    try:
        # Check if voice exists
        voice_data = voice_manager.get_voice(voice_id)
        if not voice_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Voice '{voice_id}' not found",
            )

        # Get existing profile
        from ..models.voice_storage import voice_storage

        existing_profile = voice_storage.get_voice_profile(voice_id)

        # Enhance or create profile
        from ..services.voice_profiler import voice_profiler
        import logging
        logger = logging.getLogger(__name__)

        try:
            if existing_profile and request.keywords:
                # Enhance existing profile
                logger.info(f"Enhancing existing profile for voice {voice_id} with keywords: {request.keywords}")
                updated_voice = voice_manager.enhance_voice_profile(
                    voice_id=voice_id,
                    keywords=request.keywords or [],
                )
                message = "Profile enhanced successfully"
            else:
                # Create new profile
                logger.info(f"Creating new profile for voice {voice_id} with keywords: {request.keywords}")
                profile = voice_profiler.profile_voice_from_audio(
                    voice_name=voice_data.get("name", voice_id),
                    voice_description=voice_data.get("description"),
                    keywords=request.keywords,
                    ollama_url=request.ollama_url,
                    ollama_model=request.ollama_model,
                )

                if profile:
                    # Ensure keywords are saved
                    if request.keywords:
                        profile["keywords"] = request.keywords
                    voice_storage.update_voice_profile(voice_id, profile)
                    logger.info(f"Profile created and saved for voice {voice_id}")
                    message = "Profile created successfully"
                else:
                    logger.warning(f"Profile creation returned empty profile for voice {voice_id}")
                    message = "Profile creation attempted but returned empty result"
        except RuntimeError as e:
            # RuntimeError means Ollama is not available or model missing
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e),
            ) from e

        # Get updated profile
        profile_data = voice_storage.get_voice_profile(voice_id)

        if not profile_data:
            return VoiceProfileResponse(
                success=True,
                message="Profile operation completed but no profile data available",
                profile=None,
            )

        # Parse timestamps
        created_at = profile_data.get("created_at")
        updated_at = profile_data.get("updated_at")

        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                created_at = None

        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                updated_at = None

        profile = VoiceProfile(
            cadence=profile_data.get("cadence"),
            tone=profile_data.get("tone"),
            vocabulary_style=profile_data.get("vocabulary_style"),
            sentence_structure=profile_data.get("sentence_structure"),
            unique_phrases=profile_data.get("unique_phrases", []),
            keywords=profile_data.get("keywords", []),
            profile_text=profile_data.get("profile_text"),
            created_at=created_at,
            updated_at=updated_at,
        )

        return VoiceProfileResponse(
            success=True,
            message=message,
            profile=profile,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create/update voice profile: {str(e)}",
        ) from e


@router.put(
    "/{voice_id}/profile/keywords",
    response_model=VoiceProfileResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def update_voice_profile_keywords(
    voice_id: str,
    request: VoiceProfileRequest,
) -> VoiceProfileResponse:
    """
    Update voice profile keywords and re-profile.

    Args:
        voice_id: Voice identifier
        request: Profile request with keywords

    Returns:
        Voice profile response
    """
    try:
        if not request.keywords:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Keywords are required",
            )

        # Check if voice exists
        voice_data = voice_manager.get_voice(voice_id)
        if not voice_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Voice '{voice_id}' not found",
            )

        # Enhance profile with keywords
        try:
            updated_voice = voice_manager.enhance_voice_profile(
                voice_id=voice_id,
                keywords=request.keywords,
                ollama_url=request.ollama_url,
                ollama_model=request.ollama_model,
            )
        except RuntimeError as e:
            # RuntimeError means Ollama is not available or model missing
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e),
            ) from e

        # Get updated profile
        from ..models.voice_storage import voice_storage

        profile_data = voice_storage.get_voice_profile(voice_id)

        if not profile_data:
            return VoiceProfileResponse(
                success=True,
                message="Profile updated but no profile data available",
                profile=None,
            )

        # Parse timestamps
        created_at = profile_data.get("created_at")
        updated_at = profile_data.get("updated_at")

        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                created_at = None

        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                updated_at = None

        profile = VoiceProfile(
            cadence=profile_data.get("cadence"),
            tone=profile_data.get("tone"),
            vocabulary_style=profile_data.get("vocabulary_style"),
            sentence_structure=profile_data.get("sentence_structure"),
            unique_phrases=profile_data.get("unique_phrases", []),
            keywords=profile_data.get("keywords", []),
            profile_text=profile_data.get("profile_text"),
            created_at=created_at,
            updated_at=updated_at,
        )

        return VoiceProfileResponse(
            success=True,
            message="Profile keywords updated successfully",
            profile=profile,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update profile keywords: {str(e)}",
        ) from e


@router.post(
    "/{voice_id}/profile/generate",
    response_model=VoiceProfileResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def generate_voice_profile(
    voice_id: str,
    request: VoiceProfileRequest,
) -> VoiceProfileResponse:
    """
    Manually trigger voice profile generation.

    Args:
        voice_id: Voice identifier
        request: Profile request with optional keywords

    Returns:
        Voice profile response
    """
    try:
        import logging
        logger = logging.getLogger(__name__)

        # Check if voice exists
        voice_data = voice_manager.get_voice(voice_id)
        if not voice_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Voice '{voice_id}' not found",
            )

        # Get existing profile
        from ..models.voice_storage import voice_storage
        from ..services.voice_profiler import voice_profiler

        existing_profile = voice_storage.get_voice_profile(voice_id)

        logger.info(f"Manually generating profile for voice {voice_id} with keywords: {request.keywords}")

        # Generate or enhance profile
        try:
            if existing_profile and request.keywords:
                # Enhance existing profile
                profile = voice_profiler.enhance_profile_with_keywords(
                    voice_name=voice_data.get("name", voice_id),
                    existing_profile=existing_profile,
                    keywords=request.keywords or [],
                    ollama_url=request.ollama_url,
                    ollama_model=request.ollama_model,
                )
                message = "Profile enhanced successfully"
            else:
                # Create new profile
                profile = voice_profiler.profile_voice_from_audio(
                    voice_name=voice_data.get("name", voice_id),
                    voice_description=voice_data.get("description"),
                    keywords=request.keywords,
                    ollama_url=request.ollama_url,
                    ollama_model=request.ollama_model,
                )
                message = "Profile generated successfully"
        except RuntimeError as e:
            # RuntimeError means Ollama is not available or model missing
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(e),
            ) from e

        if not profile:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Profile generation returned empty result",
            )

        # Ensure keywords are saved
        if request.keywords:
            profile["keywords"] = request.keywords

        # Save profile
        voice_storage.update_voice_profile(voice_id, profile)
        logger.info(f"Profile saved for voice {voice_id}")

        # Get updated profile
        profile_data = voice_storage.get_voice_profile(voice_id)

        if not profile_data:
            return VoiceProfileResponse(
                success=True,
                message=message,
                profile=None,
            )

        # Parse timestamps
        created_at = profile_data.get("created_at")
        updated_at = profile_data.get("updated_at")

        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                created_at = None

        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                updated_at = None

        profile_response = VoiceProfile(
            cadence=profile_data.get("cadence"),
            tone=profile_data.get("tone"),
            vocabulary_style=profile_data.get("vocabulary_style"),
            sentence_structure=profile_data.get("sentence_structure"),
            unique_phrases=profile_data.get("unique_phrases", []),
            keywords=profile_data.get("keywords", []),
            profile_text=profile_data.get("profile_text"),
            created_at=created_at,
            updated_at=updated_at,
        )

        return VoiceProfileResponse(
            success=True,
            message=message,
            profile=profile_response,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except HTTPException:
        raise
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Failed to generate profile: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate profile: {str(e)}",
        ) from e
