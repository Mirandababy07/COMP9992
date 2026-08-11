"""
Simplified data models for ESG report encoding
"""

from typing import Dict, List, Optional, Union
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


class MetricCategory(str, Enum):
    """Metric category enumeration"""
    ENVIRONMENTAL = "environmental"
    SOCIAL = "social"
    GOVERNANCE = "governance"
    GENERAL = "general"


class MetricSource(str, Enum):
    """Metric source enumeration"""
    GRI = "gri"
    SASB = "sasb"
    CDP = "cdp"
    TCFD = "tcfd"
    UNGC = "ungc"
    CUSTOM = "custom"


class ESGMetric(BaseModel):
    """ESG metric model"""
    
    metric_id: str = Field(..., description="Metric unique identifier")
    metric_name: str = Field(..., description="Metric name")
    metric_code: str = Field(..., description="Metric code")
    category: MetricCategory = Field(..., description="Metric category")
    source: MetricSource = Field(..., description="Metric source")
    keywords: List[str] = Field(default_factory=list, description="Keywords list")
    description: str = Field(default="", description="Metric description")
    unit: Optional[str] = Field(default=None, description="Metric unit")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation time")
    # Additional SASB fields for display
    sasb_category: str = Field(default="", description="Original SASB category (Quantitative/Qualitative)")
    sasb_type: str = Field(default="", description="Original SASB type")
    sasb_topic: Optional[str] = Field(default=None, description="Original SASB topic")


class SemanticExpansion(BaseModel):
    """Semantic expansion model"""
    
    metric_id: str = Field(..., description="Metric ID")
    semantic_description: str = Field(..., description="Semantic description")
    expanded_keywords: List[str] = Field(default_factory=list, description="Expanded keywords")
    context_information: str = Field(default="", description="Context information")
    embedding: Optional[List[float]] = Field(default=None, description="Semantic embedding vector")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation time")


class MetricCollection(BaseModel):
    """Metric collection model"""
    
    collection_id: str = Field(..., description="Collection ID")
    collection_name: str = Field(..., description="Collection name")
    metrics: List[ESGMetric] = Field(default_factory=list, description="Metrics list")
    semantic_expansions: List[SemanticExpansion] = Field(default_factory=list, description="Semantic expansions list")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation time")


class RetrievalResult(BaseModel):
    """Retrieval result model"""
    
    segment_id: str = Field(..., description="Segment ID")
    content: str = Field(..., description="Segment content")
    page_number: int = Field(..., description="Page number")
    score: float = Field(..., description="Relevance score")
    retrieval_type: str = Field(..., description="Retrieval type (keyword/semantic)")
    matched_keywords: List[str] = Field(default_factory=list, description="Matched keywords")
    metric_id: str = Field(..., description="Related metric ID")


class MetricRetrievalResult(BaseModel):
    """Metric retrieval result model"""
    
    metric_id: str = Field(..., description="Metric ID")
    metric_name: str = Field(..., description="Metric name")
    metric_code: str = Field(..., description="Metric code")
    keyword_results: List[RetrievalResult] = Field(default_factory=list, description="Keyword retrieval results")
    semantic_results: List[RetrievalResult] = Field(default_factory=list, description="Semantic retrieval results")
    combined_results: List[RetrievalResult] = Field(default_factory=list, description="Combined retrieval results")
    total_matches: int = Field(default=0, description="Total matches")


class TextSegment(BaseModel):
    """Text segment model"""
    
    segment_id: str = Field(..., description="Segment unique identifier")
    content: str = Field(..., description="Segment text content")
    page_number: int = Field(..., description="Page number")
    position_y: float = Field(..., description="Y coordinate position in page")
    

class DocumentContent(BaseModel):
    """Document content model"""
    
    document_id: str = Field(..., description="Document unique identifier")
    file_path: str = Field(..., description="File path")
    segments: List[TextSegment] = Field(..., description="Text segments list")
    markdown_content: str = Field(..., description="Complete markdown format content")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation time")


class SegmentEmbedding(BaseModel):
    """Segment embedding model"""
    
    segment_id: str = Field(..., description="Segment ID")
    embedding: List[float] = Field(..., description="Embedding vector")
    

class ReportContent(BaseModel):
    """Report content model"""
    
    document_id: str = Field(..., description="Document ID")
    document_content: DocumentContent = Field(..., description="Document content")
    # NOTE:
    # - embeddings may be absent in legacy / chat-only scenarios, so this must allow empty values
    #   to avoid immediate Pydantic validation failures.
    # - we will still try to backfill and persist embeddings during upload or first chat load
    #   to preserve retrieval performance.
    embeddings: List[SegmentEmbedding] = Field(default_factory=list, description="Embedding vectors list")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation time")
    

class ProcessingConfig(BaseModel):
    """Processing configuration"""
    
    # Text extraction configuration
    min_text_length: int = Field(default=10, description="Minimum text length")
    
    # Embedding configuration
    embedding_model: str = Field(default="BAAI/bge-m3", description="Embedding model name")
    batch_size: int = Field(default=32, description="Batch size")
    max_length: int = Field(default=512, description="Maximum text length")
    
    # Device configuration
    #device: str = Field(default="cpu", description="Computing device")
    device: str = Field(default="cuda", description="Computing device")
    
    # Retrieval configuration
    top_k: int = Field(default=10, description="Number of retrieval results")
    similarity_threshold: float = Field(default=0.3, description="Similarity threshold")
    
    # LLM configuration
    llm_api_key: Optional[str] = Field(default=None, description="LLM API key")
    llm_model: str = Field(default="qwen-plus-2025-07-28", description="LLM model name")
    llm_base_url: Optional[str] = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1", description="LLM API base URL")


class DisclosureStatus(str, Enum):
    """Disclosure status enumeration"""
    FULLY_DISCLOSED = "fully_disclosed"           # Fully disclosed
    PARTIALLY_DISCLOSED = "partially_disclosed"   # Partially disclosed  
    NOT_DISCLOSED = "not_disclosed"               # Not disclosed


class ReportSegment(BaseModel):
    """Report content segment"""
    segment_id: str = Field(..., description="Segment ID")
    content: str = Field(..., description="Segment content")
    page_number: Optional[int] = Field(default=None, description="Page number")
    section_title: Optional[str] = Field(default=None, description="Section title")


class DisclosureAnalysis(BaseModel):
    """Disclosure analysis result for a single metric"""
    metric_id: str = Field(..., description="Metric ID")
    metric_name: str = Field(..., description="Metric name")
    metric_code: str = Field(default="", description="Metric code")
    disclosure_status: DisclosureStatus = Field(..., description="Disclosure status")
    reasoning: str = Field(..., description="LLM analysis reasoning")
    evidence_segments: List[str] = Field(default_factory=list, description="Evidence segment ID list")
    improvement_suggestions: List[str] = Field(default_factory=list, description="Improvement suggestions")
    # Additional SASB fields for display
    category: str = Field(default="", description="Metric category (Quantitative/Qualitative)")
    topic: str = Field(default="", description="SASB topic / theme (e.g. Energy Management, Data Privacy)")
    unit: str = Field(default="", description="Metric unit")
    type: str = Field(default="", description="Metric type")
    # NOTE:
    # - value/page/context must support both quantitative disclosures with numeric values
    #   and qualitative disclosures with narrative-only output.
    # - value: if present, keep only the numeric value; use "n/a" when not quantified or not disclosed;
    #   keep reasoning / narrative in reasoning and context.
    # - context is used by the frontend hover/Popover to show evidence summary / excerpt and for trace-back.
    value: Optional[Union[str, int, float]] = Field(
        default=None,
        description="Metric-specific numeric disclosure only; otherwise 'n/a'",
    )
    context: Optional[str] = Field(default=None, description="Evidence context/excerpt for the found value")
    page: Optional[int] = Field(default=None, description="Page number where value/context is found")


class ComplianceAssessment(BaseModel):
    """Overall compliance assessment report"""
    report_id: str = Field(..., description="Report ID")
    assessment_date: datetime = Field(default_factory=datetime.now, description="Assessment date")
    total_metrics_analyzed: int = Field(..., description="Total number of analyzed metrics")
    disclosure_summary: Dict[DisclosureStatus, int] = Field(..., description="Statistics for each status")
    metric_analyses: List[DisclosureAnalysis] = Field(default_factory=list, description="Metric analysis list")
    overall_compliance_score: float = Field(ge=0.0, le=1.0, description="Overall compliance score")
    report_file_path: str = Field(..., description="Report file path")
    framework: Optional[str] = Field(None, description="Framework used (e.g., SASB, GRI)")
    industry: Optional[str] = Field(None, description="Industry sector")
    semi_industry: Optional[str] = Field(None, description="Sub-industry sector")


class ChatMessage(BaseModel):
    """Chat message model"""
    role: str = Field(..., description="Role (user/assistant/system)")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(default_factory=datetime.now, description="Timestamp")


class ChatSession(BaseModel):
    """Chat session model"""
    session_id: str = Field(..., description="Session ID")
    messages: List[ChatMessage] = Field(default_factory=list, description="Message history")
    report_context: Optional[str] = Field(default=None, description="Report context ID")
    compliance_context: Optional[str] = Field(default=None, description="Compliance assessment context ID")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation time")
    updated_at: datetime = Field(default_factory=datetime.now, description="Update time")


class ChatRequest(BaseModel):
    """Chat request model"""
    session_id: Optional[str] = Field(default=None, description="Session ID")
    message: str = Field(..., description="User message")
    include_context: bool = Field(default=True, description="Whether to include context")
    # Optional UI/runtime context (e.g., Cross Analysis: selected file_ids, current taxonomy node)
    # This must remain optional for backward compatibility.
    context: Optional[Dict[str, Union[str, int, float, bool, List, Dict]]] = Field(
        default=None,
        description="Optional context payload injected by the frontend (ids, dimension/topic/metric, etc.)"
    )


class CrossReportMeta(BaseModel):
    """Minimal report metadata for cross-report analysis."""

    file_id: str
    filename: Optional[str] = None
    uploaded_at: Optional[str] = None
    framework: Optional[str] = None
    industry: Optional[str] = None
    semi_industry: Optional[str] = None


class CrossCompareRequest(BaseModel):
    """Cross report compare request."""

    file_ids: List[str]
    dimension: str
    topic: str
    metrics: Optional[List[str]] = None


class CrossEvidenceSnippet(BaseModel):
    segment_id: Optional[str] = None
    page_number: Optional[int] = None
    content: str


class CrossMetricValue(BaseModel):
    name: str
    value: Optional[str] = None
    unit: Optional[str] = None
    page: Optional[int] = None
    evidence_segments: List[str] = Field(default_factory=list)


class CrossReportCompareItem(BaseModel):
    meta: CrossReportMeta
    metrics: List[CrossMetricValue] = Field(default_factory=list)
    summary: str = ""
    evidence: List[CrossEvidenceSnippet] = Field(default_factory=list)


class CrossCompareResponse(BaseModel):
    dimension: str
    topic: str
    results: List[CrossReportCompareItem]
    insight: str = ""


class CrossSummaryResponse(BaseModel):
    reports: List[CrossReportMeta]
    available: Dict[str, List[str]] = Field(default_factory=dict, description="file_id -> available metric names")


class ChatResponse(BaseModel):
    """Chat response model"""
    session_id: str = Field(..., description="Session ID")
    response: str = Field(..., description="Bot response")
    relevant_segments: List[str] = Field(default_factory=list, description="Relevant segment IDs")


# Authentication models
class LoginRequest(BaseModel):
    """Login request model"""
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="User password")


class RegisterRequest(BaseModel):
    """Register request model"""
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="User password")
    name: str = Field(..., description="User name")


class AuthResponse(BaseModel):
    """Authentication response model"""
    token: str = Field(..., description="JWT token")
    userId: int = Field(..., description="User ID")
    # 💡 return user name so frontend can display name instead of email
    name: str = Field(..., description="User name")


class User(BaseModel):
    """User data model (for internal storage)"""
    userId: int = Field(..., description="User ID")
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="User password (plain text)")
    name: str = Field(..., description="User name")
    sessionActive: bool = Field(default=True, description="Session active status")
