"""Verified task and trajectory data generation."""

from .generator import audit_split_leakage, generate_dataset, write_dataset
from .exporters import GenericMessagesExporter, OpenAIChatExporter, get_exporter
from .deepseek import DeepSeekProvider
from .models import (
    ForbiddenBehavior,
    StateCondition,
    TaskLineage,
    TaskSpec,
    Trajectory,
    TrajectoryMessage,
    TrajectoryToolCall,
)
from .parsing import CandidateBundle, CandidateParseError, parse_candidate
from .pipeline import ProviderGenerationPipeline, ProviderPipelineResult, RejectedCandidate
from .prompting import PROMPT_VERSION, build_candidate_prompt
from .provider import (
    GenerationRequest,
    GenerationResponse,
    FileCachedProvider,
    MockTextProvider,
    OpenAICompatibleSettings,
    ProviderCapabilities,
    ProviderError,
    ProviderNotConfigured,
    ProviderRetryPolicy,
    ProviderUsage,
    RetryingProvider,
    RateLimitedProvider,
    load_local_environment,
    write_local_environment,
    TextProvider,
)
from .verifier import VerificationIssue, VerificationReport, validate_task, verify_trajectory

__all__ = [
    "ForbiddenBehavior",
    "DeepSeekProvider",
    "GenerationRequest",
    "GenerationResponse",
    "FileCachedProvider",
    "GenericMessagesExporter",
    "MockTextProvider",
    "OpenAIChatExporter",
    "OpenAICompatibleSettings",
    "PROMPT_VERSION",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderGenerationPipeline",
    "ProviderNotConfigured",
    "ProviderPipelineResult",
    "ProviderRetryPolicy",
    "ProviderUsage",
    "RejectedCandidate",
    "RetryingProvider",
    "RateLimitedProvider",
    "StateCondition",
    "TaskLineage",
    "TaskSpec",
    "TextProvider",
    "Trajectory",
    "TrajectoryMessage",
    "TrajectoryToolCall",
    "VerificationIssue",
    "VerificationReport",
    "audit_split_leakage",
    "build_candidate_prompt",
    "generate_dataset",
    "get_exporter",
    "parse_candidate",
    "load_local_environment",
    "write_local_environment",
    "validate_task",
    "verify_trajectory",
    "write_dataset",
    "CandidateBundle",
    "CandidateParseError",
]
