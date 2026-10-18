"use client";

import {
  BookOpen,
  ChevronDown,
  Clock3,
  Download,
  FileText,
  GitBranch,
  Image as ImageIcon,
  Loader2,
  MapPin,
  MessageSquareText,
  MoreHorizontal,
  PanelLeft,
  PenLine,
  Plus,
  Send,
  Settings,
  Sparkles,
  Trash2,
  UserRound,
  WandSparkles
} from "lucide-react";
import { App as AntdAppHook } from "antd";
import { FormEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";

type PipelineStep = {
  key: string;
  name: string;
  status: "running" | "done" | "skipped";
  detail: string;
};

type NodeTrace = {
  key: string;
  name: string;
  node_type: "local" | "llm" | "image";
  status: "running" | "done" | "skipped";
  detail: string;
  prompt: string;
  result: unknown;
};

type CharacterAsset = {
  character_id: string;
  name: string;
  aliases?: string[];
  role_type: string;
  needs_reference_image?: boolean;
  reference_reason?: string;
  gender?: string;
  hair?: string;
  facial_features?: string;
  body_type?: string;
  height?: string;
  clothing?: string;
  appearance: string;
  reference_image?: string;
  reference_prompt?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
  forms?: CharacterForm[];
};

type CharacterVisualVariant = {
  variant_id: string;
  outfit?: string;
  hairstyle?: string;
  source_text?: string;
  temporary?: boolean;
  based_on_variant_id?: string;
  reference_image?: string;
  reference_prompt?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
};

type CharacterForm = {
  form_id: string;
  form_name: string;
  form_type?: string;
  gender?: string;
  age_appearance?: string;
  hair?: string;
  facial_features?: string;
  body_type?: string;
  height?: string;
  clothing?: string;
  source_text?: string;
  reference_image?: string;
  reference_prompt?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
  visual_variants?: CharacterVisualVariant[];
};

type LocationAsset = {
  location_id: string;
  name: string;
  visual_anchor: string;
  stable_elements?: string[];
  source_text?: string;
  location_hierarchy?: string;
  reference_image?: string;
  reference_prompt?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
};

type CharacterRef = {
  character_id: string;
  state_id: string;
  form_id?: string;
  form_name?: string;
  variant_id?: string;
  name: string;
  reference_image?: string;
};

type LocationRef = {
  location_id: string;
  state_id: string;
  name: string;
  reference_image?: string;
  location_hierarchy?: string;
};

type DisplayText = {
  text: string;
  text_type: "dialogue" | "monologue" | "narration" | "emotion" | "sfx" | "screen_text";
  speaker: string;
  placement_hint: string;
};

type PanelUnit = {
  panel_id: string;
  beat_id: string;
  covered_beat_ids?: string[];
  panel_type: string;
  shot_type: string;
  plot_content: string;
  original_text: string;
  display_texts: DisplayText[];
  characters: string[];
  location: string;
  image_prompt: string;
  image_url: string;
  character_refs?: CharacterRef[];
  location_ref?: LocationRef | null;
  image_status?: "pending" | "generated" | "failed" | "skipped";
  image_error?: string;
};

type BeatCharacterState = {
  character_id: string;
  state_id: string;
  form_id?: string;
  form_name?: string;
  name: string;
  appearance: string;
  clothing: string;
  hair: string;
  props: string[];
  emotion: string;
  state_note: string;
  inherited_from: string;
  reference_image?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
};

type BeatLocationState = {
  location_id: string;
  state_id: string;
  name: string;
  visual_anchor: string;
  time: string;
  lighting: string;
  weather: string;
  state_note: string;
  inherited_from: string;
  reference_image?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
};

type BeatAssetSnapshot = {
  beat_id: string;
  character_states: BeatCharacterState[];
  location_state: BeatLocationState | null;
};

type BeatUnit = {
  beat_id: string;
  beat_text: string;
  summary: string;
  beat_title?: string;
  included_beat_ids?: string[];
  beat_goal?: string;
  location_name?: string;
  character_names?: string[];
  emotional_tone?: string;
  character_states?: BeatCharacterState[];
  location_state?: BeatLocationState | null;
};

type ComicPage = {
  page_id: string;
  page_size: string;
  panels: PanelUnit[];
};

type GenerateResponse = {
  request_id: string;
  conversation_id?: string;
  conversation_title?: string;
  segment_index?: number;
  generated_at: string;
  updated_at?: string;
  revision?: number;
  title: string;
  style: string;
  text_render_mode?: "model_direct";
  skipped_safety_check: boolean;
  awaiting_asset_confirmation?: boolean;
  awaiting_image_confirmation?: boolean;
  image_confirmation_reason?: "initial" | "retry";
  image_confirmation_detail?: string;
  pipeline: PipelineStep[];
  node_traces?: NodeTrace[];
  cleaned_text: string;
  resolved_text: string;
  characters: CharacterAsset[];
  locations: LocationAsset[];
  story_plan?: unknown;
  beats: BeatUnit[];
  beat_asset_snapshots: BeatAssetSnapshot[];
  panels: PanelUnit[];
  pages: ComicPage[];
};

type ResultSummary = {
  request_id: string;
  conversation_id?: string;
  conversation_title?: string;
  segment_index?: number;
  generated_at: string;
  updated_at?: string;
  revision?: number;
  title: string;
  awaiting_image_confirmation: boolean;
  panel_count: number;
  generated_count: number;
  failed_count: number;
  skipped_count: number;
};

type ConversationHistoryGroup = {
  conversation_id: string;
  title: string;
  latest_generated_at: string;
  items: ResultSummary[];
};

type AssetImageGroup = "角色基础" | "地点基础" | "角色状态" | "地点状态" | "分镜引用";

type AssetGenerationTarget = {
  assetType: "character" | "location";
  assetId: string;
  variant: "full_body" | "base";
  formId?: string;
  variantId?: string;
};

type AssetImageItem = {
  id: string;
  group: AssetImageGroup;
  assetType: "character" | "location";
  title: string;
  subtitle: string;
  meta: string;
  imageUrl: string;
  prompt?: string;
  generationTarget?: AssetGenerationTarget;
  generationKey?: string;
  status?: "pending" | "generated" | "failed" | "skipped";
  error?: string;
  cacheKey?: string;
  lockedReason?: string;
};

type JobProgress = {
  request_id: string;
  status: "running" | "done" | "failed";
  stage_key: string;
  stage_name: string;
  detail: string;
  started_at: string;
  updated_at: string;
  finished_at: string | null;
  elapsed_seconds: number;
};

type JobError = {
  code: string;
  message: string;
  stage: string;
  retryable: boolean;
};

type ImageJobCounts = {
  total: number;
  generated: number;
  failed: number;
  skipped: number;
  pending: number;
};

type ImageJobSnapshot = {
  status: "idle" | "awaiting_confirmation" | "running" | "done" | "failed" | "skipped";
  stage: string;
  message: string;
  retryable: boolean;
  counts: ImageJobCounts;
  error?: JobError | null;
};

type JobSnapshot = {
  job_id?: string;
  result_id?: string;
  kind?: "generate" | "confirm_assets" | "generate_asset_image" | "continue_images" | "legacy";
  target_asset_key?: string;
  result_revision?: number;
  request_id: string;
  lifecycle:
    | "idle"
    | "awaiting_asset_review"
    | "planning"
    | "awaiting_image_confirmation"
    | "generating_asset_image"
    | "generating_panels"
    | "done"
    | "failed";
  running: boolean;
  message: string;
  progress?: JobProgress | null;
  panel_image_job: ImageJobSnapshot;
  asset_image_job: ImageJobSnapshot;
  error?: JobError | null;
};

type Message =
  | {
      id: string;
      role: "user";
      content: string;
      createdAt: string;
    }
  | {
      id: string;
      role: "assistant";
      content: string;
      createdAt: string;
      result: GenerateResponse;
    };

type ViewKey = "comic" | "nodes";

const navItems = [
  { label: "连续漫画", icon: BookOpen, view: "comic" },
  { label: "节点管理", icon: GitBranch, view: "nodes" }
] satisfies Array<{
  label: string;
  icon: typeof BookOpen;
  view: ViewKey;
}>;

const sampleText =
  "夜色压在旧城区的屋檐上。林夏推开咖啡馆的门，看见陆摇坐在靠窗的位置，手边放着一只银色怀表。\n陆摇抬头说：“你终于来了。”\n窗外忽然响起砰的一声，街灯接连熄灭。林夏握紧门把，发现怀表的指针正在倒转。";

const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL || "";
const selectedRequestStorageKey = "ai-comic-generator:selected-request-id";

function readStoredSelectedRequestId() {
  if (typeof window === "undefined") {
    return "";
  }
  try {
    return window.localStorage.getItem(selectedRequestStorageKey) || "";
  } catch {
    return "";
  }
}

function writeStoredSelectedRequestId(requestId: string) {
  if (typeof window === "undefined") {
    return;
  }
  try {
    if (requestId) {
      window.localStorage.setItem(selectedRequestStorageKey, requestId);
    } else {
      window.localStorage.removeItem(selectedRequestStorageKey);
    }
  } catch {
    // Browser storage can be unavailable in private or restricted contexts.
  }
}

function formatTime() {
  return new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit"
  }).format(new Date());
}

function truncate(text: string, max = 96) {
  if (text.length <= max) {
    return text;
  }
  return `${text.slice(0, max)}...`;
}

function summarizePanelImages(result: GenerateResponse | null | undefined, running = false) {
  const panels = result?.panels ?? [];
  let generated = 0;
  let failed = 0;
  let skipped = 0;

  for (const panel of panels) {
    const status = panel.image_status ?? "pending";
    if (status === "generated" && panel.image_url) {
      generated += 1;
    } else if (status === "failed") {
      failed += 1;
    } else if (status === "skipped") {
      skipped += 1;
    }
  }

  const total = panels.length;
  const pending = Math.max(0, total - generated - failed - skipped);
  return {
    total,
    generated,
    failed,
    skipped,
    pending,
    awaitingConfirmation: Boolean(result?.awaiting_image_confirmation),
    running: running && total > 0,
    complete: total > 0 && generated + failed + skipped === total
  };
}

function panelImageSummaryText(summary: ReturnType<typeof summarizePanelImages>) {
  if (!summary.total) {
    return "暂无分镜图片";
  }
  const suffix = summary.failed ? `，失败 ${summary.failed}` : summary.skipped ? `，跳过 ${summary.skipped}` : "";
  if (summary.running) {
    return `分镜图片生成中：${summary.generated}/${summary.total} 张已生成${suffix}`;
  }
  if (summary.awaitingConfirmation) {
    return `等待图片确认：${summary.generated}/${summary.total} 张已生成${suffix}`;
  }
  if (summary.complete) {
    return `分镜图片完成：${summary.generated}/${summary.total} 张已生成${suffix}`;
  }
  return `分镜图片未完成：${summary.generated}/${summary.total} 张已生成，剩余 ${summary.pending} 张${suffix}`;
}

async function apiErrorMessage(response: Response) {
  const fallback = `HTTP ${response.status}`;
  try {
    const payload = (await response.json()) as {
      detail?: string | { message?: string; code?: string; stage?: string };
      message?: string;
      code?: string;
    };
    if (typeof payload.detail === "string" && payload.detail.trim()) {
      return payload.detail;
    }
    if (payload.detail && typeof payload.detail === "object") {
      const message = payload.detail.message || payload.detail.code;
      return message ? `${message}${payload.detail.stage ? `（${payload.detail.stage}）` : ""}` : fallback;
    }
    return payload.message || payload.code || fallback;
  } catch {
    return fallback;
  }
}

function friendlyImageError(error: string) {
  if (!error) {
    return "";
  }
  if (error.includes("HTTP 500")) {
    return `图片模型接口返回 HTTP 500，已记录为生成失败，可稍后重试。${truncate(error, 120)}`;
  }
  return error;
}

function resultToSummary(result: GenerateResponse): ResultSummary {
  const imageSummary = summarizePanelImages(result);
  return {
    request_id: result.request_id,
    conversation_id: result.conversation_id || result.request_id,
    conversation_title: result.conversation_title || result.title,
    segment_index: result.segment_index || 1,
    generated_at: result.generated_at,
    updated_at: result.updated_at || result.generated_at,
    revision: result.revision || 1,
    title: result.title,
    awaiting_image_confirmation: Boolean(result.awaiting_image_confirmation),
    panel_count: imageSummary.total,
    generated_count: imageSummary.generated,
    failed_count: imageSummary.failed,
    skipped_count: imageSummary.skipped
  };
}

function conversationKey(item: ResultSummary | GenerateResponse | null | undefined) {
  if (!item) {
    return "";
  }
  return item.conversation_id || item.request_id;
}

function conversationDisplayTitle(item: ResultSummary | GenerateResponse) {
  return item.conversation_title || item.title || "新漫画对话";
}

function segmentLabel(item: ResultSummary | GenerateResponse) {
  return `第 ${item.segment_index || 1} 段`;
}

function historyMeta(item: ResultSummary) {
  if (item.awaiting_image_confirmation) {
    return `${segmentLabel(item)} · 等待图片确认（${item.generated_count}/${item.panel_count} 张已生成）`;
  }
  const failedPart = item.failed_count ? `，失败 ${item.failed_count}` : "";
  return `${segmentLabel(item)} · ${item.generated_count}/${item.panel_count} 张已生成${failedPart}`;
}

function historySortTime(item: ResultSummary) {
  const timestamp = Date.parse(item.updated_at || item.generated_at);
  return Number.isFinite(timestamp) ? timestamp : 0;
}

function mergeHistoryItem(current: ResultSummary[], nextItem: ResultSummary) {
  const byRequestId = new Map<string, ResultSummary>();
  for (const item of current) {
    byRequestId.set(item.request_id, item);
  }
  byRequestId.set(nextItem.request_id, nextItem);
  return [...byRequestId.values()]
    .sort((left, right) => historySortTime(right) - historySortTime(left))
    .slice(0, 30);
}

function groupHistoryByConversation(history: ResultSummary[]): ConversationHistoryGroup[] {
  const groups = new Map<string, ConversationHistoryGroup>();
  for (const item of history) {
    const key = conversationKey(item);
    const existing = groups.get(key);
    if (existing) {
      existing.items.push(item);
      if (historySortTime(item) > historySortTime({ ...item, updated_at: existing.latest_generated_at })) {
        existing.latest_generated_at = item.updated_at || item.generated_at;
      }
      continue;
    }
    groups.set(key, {
      conversation_id: key,
      title: conversationDisplayTitle(item),
      latest_generated_at: item.updated_at || item.generated_at,
      items: [item]
    });
  }
  return [...groups.values()]
    .map((group) => ({
      ...group,
      items: group.items.sort((left, right) => (left.segment_index || 1) - (right.segment_index || 1))
    }))
    .sort((left, right) => Date.parse(right.latest_generated_at) - Date.parse(left.latest_generated_at));
}

function mediaUrl(url: string) {
  if (url.startsWith("/api/")) {
    return `${apiBase}${url}`;
  }
  return url;
}

function ImageWithFallback({
  src,
  alt,
  className,
  loading,
  fallback
}: {
  src: string;
  alt: string;
  className?: string;
  loading?: "eager" | "lazy";
  fallback: ReactNode;
}) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  if (!src || failed) {
    return <>{fallback}</>;
  }

  return (
    <img
      src={mediaUrl(src)}
      alt={alt}
      loading={loading}
      className={className}
      onError={() => setFailed(true)}
    />
  );
}

function isAssetReferenceProgress(progress: JobProgress | null) {
  return progress?.stage_key === "asset_reference_images" || progress?.stage_key === "character_reference_images";
}

export default function Home() {
  const { message: antdMessage } = AntdAppHook.useApp();
  const [input, setInput] = useState("");
  const [style, setStyle] = useState("国漫电影感");
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState("");
  const [activeView, setActiveView] = useState<ViewKey>("comic");
  const [activeRequestId, setActiveRequestId] = useState("");
  const [progress, setProgress] = useState<JobProgress | null>(null);
  const [jobSnapshots, setJobSnapshots] = useState<Record<string, JobSnapshot>>({});
  const [trackedJobs, setTrackedJobs] = useState<Record<string, JobSnapshot>>({});
  const [messages, setMessages] = useState<Message[]>([]);
  const [resultHistory, setResultHistory] = useState<ResultSummary[]>([]);
  const [openHistoryMenuId, setOpenHistoryMenuId] = useState("");
  const [selectedRequestId, setSelectedRequestId] = useState("");
  const [currentConversationId, setCurrentConversationId] = useState("");
  const [openingHistoryRequestId, setOpeningHistoryRequestId] = useState("");
  const [pendingImageRequestId, setPendingImageRequestId] = useState("");
  const [continuingImageRequestId, setContinuingImageRequestId] = useState("");
  const [isCancellingGeneration, setIsCancellingGeneration] = useState(false);
  const [generatingAssetIds, setGeneratingAssetIds] = useState<string[]>([]);
  const historyOpenTokenRef = useRef(0);
  const generatingAssetIdSetRef = useRef<Set<string>>(new Set());
  const cancelledRequestIdSetRef = useRef<Set<string>>(new Set());
  const generationAbortControllerRef = useRef<AbortController | null>(null);
  const manuallySelectedViewRef = useRef(false);
  const historyLoadedRef = useRef(false);

  const selectedResult = useMemo(() => {
    if (!selectedRequestId) {
      return null;
    }
    const found = [...messages]
      .reverse()
      .find((message) => message.role === "assistant" && message.result.request_id === selectedRequestId);
    return found?.role === "assistant" ? found.result : null;
  }, [messages, selectedRequestId]);
  const selectedJob = selectedResult?.request_id ? jobSnapshots[selectedResult.request_id] : null;
  const conversationHistoryGroups = useMemo(() => groupHistoryByConversation(resultHistory), [resultHistory]);
  const activeConversationId = currentConversationId || conversationKey(selectedResult);
  const activeConversationGroup = useMemo(
    () => conversationHistoryGroups.find((group) => group.conversation_id === activeConversationId) || null,
    [activeConversationId, conversationHistoryGroups]
  );
  const selectedRequestIdRef = useRef("");
  const trackedJobsRef = useRef<Record<string, JobSnapshot>>({});
  const trackedJobIds = useMemo(() => Object.keys(trackedJobs).sort(), [trackedJobs]);
  const trackedJobIdsKey = trackedJobIds.join("|");

  useEffect(() => {
    selectedRequestIdRef.current = selectedRequestId;
  }, [selectedRequestId]);

  useEffect(() => {
    trackedJobsRef.current = trackedJobs;
  }, [trackedJobs]);

  useEffect(() => {
    if (!historyLoadedRef.current) {
      return;
    }
    writeStoredSelectedRequestId(selectedRequestId);
  }, [selectedRequestId]);

  function jobNeedsTracking(job: JobSnapshot) {
    return Boolean(job.job_id && job.running);
  }

  function upsertJobSnapshot(job: JobSnapshot) {
    setJobSnapshots((current) => ({ ...current, [job.request_id]: job }));
    if (jobNeedsTracking(job)) {
      setTrackedJobs((current) => ({ ...current, [job.job_id as string]: job }));
    }
    if (job.progress) {
      setProgress(job.progress);
    }
  }

  async function fetchJobSnapshot(requestId: string) {
    const response = await fetch(`${apiBase}/api/job/${requestId}`, {
      cache: "no-store"
    });
    if (!response.ok) {
      return null;
    }
    const job = (await response.json()) as JobSnapshot;
    upsertJobSnapshot(job);
    return job;
  }

  function removeTrackedJob(jobId: string) {
    setTrackedJobs((current) => {
      if (!current[jobId]) {
        return current;
      }
      const next = { ...current };
      delete next[jobId];
      return next;
    });
  }

  function removeGeneratingAssetKey(assetKey: string) {
    if (!assetKey || !generatingAssetIdSetRef.current.has(assetKey)) {
      return;
    }
    generatingAssetIdSetRef.current.delete(assetKey);
    setGeneratingAssetIds(Array.from(generatingAssetIdSetRef.current));
  }

  async function fetchTrackedJobSnapshot(jobId: string) {
    const response = await fetch(`${apiBase}/api/jobs/${jobId}`, {
      cache: "no-store"
    });
    if (!response.ok) {
      return null;
    }
    const job = (await response.json()) as JobSnapshot;
    upsertJobSnapshot(job);
    return job;
  }

  function upsertAssistantResult(result: GenerateResponse) {
    if (result.conversation_id) {
      setCurrentConversationId(result.conversation_id);
    }
    setResultHistory((current) => {
      const nextSummary = resultToSummary(result);
      return mergeHistoryItem(current, nextSummary);
    });
    setMessages((current) => {
      const existingIndex = current.findIndex(
        (message) => message.role === "assistant" && message.result.request_id === result.request_id
      );
      const job = jobSnapshots[result.request_id];
      const panelJobRunning =
        job?.panel_image_job.status === "running" ||
        continuingImageRequestId === result.request_id ||
        (activeRequestId === result.request_id && progress?.stage_key === "image_generation" && progress.status === "running");
      const imageSummary = summarizePanelImages(result, panelJobRunning);
      const waitingMessage =
        result.image_confirmation_reason === "retry"
          ? `${result.title} 图片生成未完成，等待确认是否重新调用 API（${imageSummary.generated}/${imageSummary.total}）`
          : `${result.title} 已完成文本节点，等待图片确认（${imageSummary.generated}/${imageSummary.total}）`;
	      const nextAssistant: Message = {
	        id: existingIndex >= 0 ? current[existingIndex].id : crypto.randomUUID(),
	        role: "assistant",
	        content: result.awaiting_image_confirmation
	          ? waitingMessage
	          : imageSummary.running
	            ? `${result.title} ${panelImageSummaryText(imageSummary)}`
	            : `${result.title} ${panelImageSummaryText(imageSummary)}`,
        createdAt: existingIndex >= 0 ? current[existingIndex].createdAt : formatTime(),
        result
      };
      if (existingIndex < 0) {
        return [...current, nextAssistant];
      }
      return current.map((message, index) => (index === existingIndex ? nextAssistant : message));
    });
  }

  async function recoverGeneratedResult(requestId: string, forceSelect = false) {
    try {
      const resultResponse = await fetch(`${apiBase}/api/result/${requestId}`, {
        cache: "no-store"
      });
      if (!resultResponse.ok) {
        return false;
      }
      const result = (await resultResponse.json()) as GenerateResponse;
      upsertAssistantResult(result);
      const job = await fetchJobSnapshot(result.request_id);
      if (forceSelect || selectedRequestIdRef.current === result.request_id) {
        setSelectedRequestId(result.request_id);
        setPendingImageRequestId(result.awaiting_image_confirmation ? result.request_id : "");
        if (
          result.awaiting_asset_confirmation ||
          result.awaiting_image_confirmation ||
          job?.lifecycle === "awaiting_asset_review" ||
          job?.lifecycle === "awaiting_image_confirmation"
        ) {
          setActiveView("nodes");
        } else {
          setActiveView("comic");
        }
      }
      if (job?.lifecycle === "failed") {
        setError(job.error?.message || job.message || "生成失败");
        return false;
      }
      setError("");
      return true;
    } catch {
      return false;
    }
  }

  async function openSavedResult(requestId: string) {
    const openToken = historyOpenTokenRef.current + 1;
    historyOpenTokenRef.current = openToken;
    manuallySelectedViewRef.current = false;
    setSelectedRequestId(requestId);
    setOpeningHistoryRequestId(requestId);
    setOpenHistoryMenuId("");
    try {
      const response = await fetch(`${apiBase}/api/result/${requestId}`, {
        cache: "no-store"
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const result = (await response.json()) as GenerateResponse;
      if (historyOpenTokenRef.current !== openToken) {
        return;
      }
      upsertAssistantResult(result);
      await fetchJobSnapshot(result.request_id);
      if (result.awaiting_image_confirmation) {
        setPendingImageRequestId(result.request_id);
        setActiveView("nodes");
      } else {
        setPendingImageRequestId("");
        setActiveView("comic");
      }
      setOpeningHistoryRequestId("");
    } catch {
      if (historyOpenTokenRef.current === openToken) {
        setSelectedRequestId((current) => (current === requestId ? "" : current));
        setOpeningHistoryRequestId("");
        antdMessage.error("历史结果读取失败");
      }
    }
  }

  async function deleteSavedResult(requestId: string) {
    const deletingItem = resultHistory.find((item) => item.request_id === requestId);
    try {
      const response = await fetch(`${apiBase}/api/result/${requestId}`, {
        method: "DELETE"
      });
      const alreadyDeleted = response.status === 404;
      if (!response.ok && !alreadyDeleted) {
        throw new Error(`HTTP ${response.status}`);
      }
      setResultHistory((current) => current.filter((item) => item.request_id !== requestId));
      setJobSnapshots((current) => {
        const next = { ...current };
        delete next[requestId];
        return next;
      });
      setTrackedJobs((current) => {
        const next = { ...current };
        for (const [jobId, job] of Object.entries(current)) {
          if (job.request_id === requestId || job.result_id === requestId) {
            delete next[jobId];
          }
        }
        return next;
      });
      setMessages((current) =>
        current.filter((message) => message.role !== "assistant" || message.result.request_id !== requestId)
      );
      if (activeRequestId === requestId) {
        setActiveRequestId("");
        setIsGenerating(false);
        setProgress(null);
      }
      if (pendingImageRequestId === requestId) {
        setPendingImageRequestId("");
      }
      if (continuingImageRequestId === requestId) {
        setContinuingImageRequestId("");
      }
      if (generatingAssetIdSetRef.current.size) {
        generatingAssetIdSetRef.current.clear();
        setGeneratingAssetIds([]);
      }
      if (selectedRequestId === requestId) {
        setSelectedRequestId("");
        writeStoredSelectedRequestId("");
      }
      if (deletingItem && conversationKey(deletingItem) === currentConversationId) {
        const hasOtherItems = resultHistory.some(
          (item) => item.request_id !== requestId && conversationKey(item) === currentConversationId
        );
        if (!hasOtherItems) {
          setCurrentConversationId("");
        }
      }
      if (openingHistoryRequestId === requestId) {
        setOpeningHistoryRequestId("");
      }
      setOpenHistoryMenuId("");
      try {
        const historyResponse = await fetch(`${apiBase}/api/results`, {
          cache: "no-store"
        });
        if (historyResponse.ok) {
          setResultHistory((await historyResponse.json()) as ResultSummary[]);
        }
      } catch {
        // 本地状态已经删除成功，刷新历史失败不阻断用户操作。
      }
      antdMessage.success(alreadyDeleted ? "历史记录已清理" : "历史记录已删除");
    } catch {
      antdMessage.error("历史记录删除失败");
    }
  }

  function startNewComic() {
    historyOpenTokenRef.current += 1;
    setMessages([]);
    setInput("");
    setError("");
    setProgress(null);
    setJobSnapshots({});
    setTrackedJobs({});
    setActiveRequestId("");
    setSelectedRequestId("");
    setCurrentConversationId("");
    setOpeningHistoryRequestId("");
    setPendingImageRequestId("");
    setContinuingImageRequestId("");
    generatingAssetIdSetRef.current.clear();
    setGeneratingAssetIds([]);
    setIsGenerating(false);
    setOpenHistoryMenuId("");
    manuallySelectedViewRef.current = false;
    setActiveView("comic");
  }

  useEffect(() => {
    let cancelled = false;

    async function loadHistory() {
      try {
        const response = await fetch(`${apiBase}/api/results`, {
          cache: "no-store"
        });
        if (!response.ok) {
          return;
        }
        const history = (await response.json()) as ResultSummary[];
        if (cancelled) {
          return;
        }
        setResultHistory(history);
        if (!history.length) {
          setSelectedRequestId("");
          setCurrentConversationId("");
          historyLoadedRef.current = true;
          writeStoredSelectedRequestId("");
          return;
        }

        const storedRequestId = readStoredSelectedRequestId();
        const restoreRequestId = storedRequestId && history.some((item) => item.request_id === storedRequestId)
          ? storedRequestId
          : "";
        if (!restoreRequestId) {
          setSelectedRequestId("");
          setOpeningHistoryRequestId("");
          historyLoadedRef.current = true;
          writeStoredSelectedRequestId("");
          return;
        }

        setSelectedRequestId(restoreRequestId);
        setOpeningHistoryRequestId(restoreRequestId);
        const resultResponse = await fetch(`${apiBase}/api/result/${restoreRequestId}`, {
          cache: "no-store"
        });
        if (!resultResponse.ok || cancelled) {
          if (!cancelled) {
            setSelectedRequestId("");
            setOpeningHistoryRequestId("");
            writeStoredSelectedRequestId("");
            historyLoadedRef.current = true;
          }
          return;
        }
        const result = (await resultResponse.json()) as GenerateResponse;
        upsertAssistantResult(result);
        const latestJob = await fetchJobSnapshot(result.request_id);
        if (cancelled) {
          return;
        }
        setOpeningHistoryRequestId("");
        const lifecycle = latestJob?.lifecycle;
        if (result.awaiting_asset_confirmation || result.awaiting_image_confirmation || lifecycle === "awaiting_asset_review" || lifecycle === "awaiting_image_confirmation") {
          setPendingImageRequestId(result.awaiting_image_confirmation ? result.request_id : "");
          setActiveView("nodes");
        } else {
          setPendingImageRequestId("");
        }
        if (latestJob?.running) {
          setActiveRequestId(restoreRequestId);
          if (lifecycle === "planning" || lifecycle === "generating_panels") {
            setIsGenerating(true);
            setActiveView("nodes");
          }
        }
        historyLoadedRef.current = true;
      } catch {
        // 历史记录是增强能力，读取失败不影响当前生成。
        if (!cancelled) {
          setOpeningHistoryRequestId("");
          historyLoadedRef.current = true;
        }
      }
    }

    loadHistory();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const hasActiveAssetGeneration = generatingAssetIds.length > 0;
    if (!activeRequestId) {
      return;
    }

    let cancelled = false;

    async function pollJob() {
      try {
        const nextJob = await fetchJobSnapshot(activeRequestId);
        if (!nextJob || cancelled) {
          return;
        }
        const textOrPanelRunning = nextJob.lifecycle === "planning" || nextJob.lifecycle === "generating_panels";
        if (nextJob.running) {
          if (textOrPanelRunning && !isGenerating) {
            setIsGenerating(true);
          }
          if (!textOrPanelRunning && isGenerating) {
            setIsGenerating(false);
          }
          return;
        }
        if (!textOrPanelRunning) {
          setIsGenerating(false);
        }
        if (!hasActiveAssetGeneration) {
          setActiveRequestId("");
        }
        if (nextJob.lifecycle === "failed") {
          setError(nextJob.error?.message || nextJob.message || "生成失败");
        }
      } catch {
        // Job polling is best-effort and should not interrupt generation.
      }
    }

    async function pollProgress() {
      try {
        const response = await fetch(`${apiBase}/api/progress/${activeRequestId}`, {
          cache: "no-store"
        });
        if (!response.ok) {
          return;
        }
        const nextProgress = (await response.json()) as JobProgress;
        if (!cancelled) {
          setProgress(nextProgress);
          if (nextProgress.status === "failed") {
            setError(nextProgress.detail || "生成失败");
          }
        }
      } catch {
        // Progress polling is best-effort and should not interrupt generation.
      }
    }

    async function pollResult() {
      try {
        const response = await fetch(`${apiBase}/api/result/${activeRequestId}`, {
          cache: "no-store"
        });
        if (!response.ok) {
          return;
        }
        const nextResult = (await response.json()) as GenerateResponse;
        if (!cancelled) {
          upsertAssistantResult(nextResult);
          const isViewingActiveRequest = selectedRequestIdRef.current === nextResult.request_id;
          const shouldRespectManualView = manuallySelectedViewRef.current;
          if (nextResult.awaiting_image_confirmation && isViewingActiveRequest) {
            setPendingImageRequestId(nextResult.request_id);
          } else if (nextResult.awaiting_asset_confirmation && isViewingActiveRequest) {
            setPendingImageRequestId("");
          } else if (isViewingActiveRequest) {
            setPendingImageRequestId((current) => (current === nextResult.request_id ? "" : current));
          }
          if (!isViewingActiveRequest) {
            return;
          }
          if ((nextResult.awaiting_asset_confirmation || nextResult.awaiting_image_confirmation) && !shouldRespectManualView) {
            setActiveView("nodes");
          } else if ((isGenerating || hasActiveAssetGeneration) && !shouldRespectManualView) {
            setActiveView("nodes");
          } else if (!shouldRespectManualView) {
            setActiveView("comic");
          }
        }
      } catch {
        // Partial result polling starts only after the backend has built the panel structure.
      }
    }

    pollJob();
    pollResult();
    const timer = window.setInterval(() => {
      pollJob();
      pollProgress();
      pollResult();
    }, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeRequestId, generatingAssetIds.length, isGenerating]);

  useEffect(() => {
    const jobIds = trackedJobIdsKey ? trackedJobIdsKey.split("|") : [];
    if (!jobIds.length) {
      return;
    }

    let cancelled = false;

    async function fetchResultForJob(job: JobSnapshot) {
      const requestId = job.result_id || job.request_id;
      if (!requestId) {
        return null;
      }
      const response = await fetch(`${apiBase}/api/result/${requestId}`, {
        cache: "no-store"
      });
      if (!response.ok || cancelled) {
        return null;
      }
      const result = (await response.json()) as GenerateResponse;
      upsertAssistantResult(result);

      const isSelected = selectedRequestIdRef.current === result.request_id;
      const shouldSelect = !selectedRequestIdRef.current || isSelected || activeRequestId === result.request_id;
      if (shouldSelect) {
        setSelectedRequestId(result.request_id);
      }
      if (isSelected || shouldSelect) {
        if (result.awaiting_image_confirmation) {
          setPendingImageRequestId(result.request_id);
        } else {
          setPendingImageRequestId((current) => (current === result.request_id ? "" : current));
        }
        if (
          result.awaiting_asset_confirmation ||
          result.awaiting_image_confirmation ||
          job.lifecycle === "planning" ||
          job.lifecycle === "generating_panels" ||
          job.lifecycle === "generating_asset_image"
        ) {
          setActiveView("nodes");
        } else if (!manuallySelectedViewRef.current) {
          setActiveView("comic");
        }
      }
      return result;
    }

    async function pollTrackedJobs() {
      await Promise.all(
        jobIds.map(async (jobId) => {
          const previousJob = trackedJobsRef.current[jobId];
          try {
            const nextJob = await fetchTrackedJobSnapshot(jobId);
            if (!nextJob || cancelled) {
              return;
            }
            await fetchResultForJob(nextJob);

            if (nextJob.running) {
              return;
            }

            removeTrackedJob(jobId);
            if (nextJob.kind === "generate_asset_image") {
              removeGeneratingAssetKey(nextJob.target_asset_key || previousJob?.target_asset_key || "");
            }
            if (nextJob.kind === "continue_images") {
              setContinuingImageRequestId((current) => (current === nextJob.request_id ? "" : current));
            }
            if (nextJob.kind !== "generate_asset_image") {
              setIsGenerating(false);
              setActiveRequestId((current) => (current === nextJob.request_id ? "" : current));
            }
            if (nextJob.lifecycle === "failed") {
              setError(nextJob.error?.message || nextJob.message || "任务失败");
            }
          } catch {
            // Job-id polling is the authoritative UI refresh path, but a single failed tick should retry.
          }
        })
      );
    }

    pollTrackedJobs();
    const timer = window.setInterval(pollTrackedJobs, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeRequestId, trackedJobIdsKey]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = input.trim();
    if (!text || isGenerating) {
      return;
    }

    setError("");
    setIsGenerating(true);
    const requestId = crypto.randomUUID();
    const continuingConversationId = activeConversationId;
    historyOpenTokenRef.current += 1;
    manuallySelectedViewRef.current = false;
    setActiveRequestId(requestId);
    setSelectedRequestId(requestId);
    setOpeningHistoryRequestId("");
    setProgress(null);
    cancelledRequestIdSetRef.current.delete(requestId);
    const abortController = new AbortController();
    generationAbortControllerRef.current = abortController;
    let taskStarted = false;
    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: text,
        createdAt: formatTime()
      }
    ]);
    setInput("");

    try {
      const response = await fetch(`${apiBase}/api/generate`, {
        method: "POST",
        signal: abortController.signal,
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          request_id: requestId,
          conversation_id: continuingConversationId || undefined,
          novel_text: text,
          style,
          text_render_mode: "model_direct",
          defer_image_generation: true
        })
      });

      if (!response.ok) {
        throw new Error(await apiErrorMessage(response));
      }

      if (cancelledRequestIdSetRef.current.has(requestId)) {
        return;
      }
      const job = (await response.json()) as JobSnapshot;
      taskStarted = true;
      upsertJobSnapshot(job);
      setActiveRequestId(job.request_id);
      setSelectedRequestId(job.request_id);
      setActiveView("nodes");
      setIsGenerating(job.running || job.lifecycle === "planning" || job.lifecycle === "generating_panels");
      if (job.lifecycle === "failed") {
        setError(job.error?.message || job.message || "生成失败");
      }
    } catch (caught) {
      if (
        cancelledRequestIdSetRef.current.has(requestId) ||
        (caught instanceof DOMException && caught.name === "AbortError")
      ) {
        return;
      }
      const messageText = caught instanceof Error ? caught.message : "后端服务未连接或生成失败";
      if (await recoverGeneratedResult(requestId, true)) {
        taskStarted = true;
        return;
      }
      setIsGenerating(false);
      setActiveRequestId("");
      setError(messageText);
      antdMessage.error(messageText);
    } finally {
      if (generationAbortControllerRef.current === abortController) {
        generationAbortControllerRef.current = null;
      }
      if (!taskStarted && !generatingAssetIdSetRef.current.size) {
        setActiveRequestId("");
      }
    }
  }

  async function cancelCurrentGeneration() {
    const requestId = activeRequestId;
    if (!requestId || isCancellingGeneration) {
      return;
    }

    cancelledRequestIdSetRef.current.add(requestId);
    setError("");
    setIsCancellingGeneration(true);
    try {
      const response = await fetch(`${apiBase}/api/generate/${requestId}/cancel`, {
        method: "POST"
      });
      if (!response.ok) {
        throw new Error(await apiErrorMessage(response));
      }
      generationAbortControllerRef.current?.abort();
      setIsGenerating(false);
      setActiveRequestId("");
      setContinuingImageRequestId("");
      antdMessage.success("已请求终止漫画生成");
    } catch (caught) {
      const messageText = caught instanceof Error ? caught.message : "终止生成失败";
      setError(messageText);
      antdMessage.error(messageText);
    } finally {
      setIsCancellingGeneration(false);
    }
  }

  async function continueImageGeneration() {
    const requestId = pendingImageRequestId || selectedResult?.request_id;
    if (!requestId || isGenerating || selectedJob?.panel_image_job.status === "running") {
      return;
    }

    let taskStarted = false;
    setError("");
    setIsGenerating(true);
    setActiveRequestId(requestId);
    setContinuingImageRequestId(requestId);
    cancelledRequestIdSetRef.current.delete(requestId);
    const abortController = new AbortController();
    generationAbortControllerRef.current = abortController;

    try {
      const response = await fetch(`${apiBase}/api/generate/${requestId}/continue-images`, {
        method: "POST",
        signal: abortController.signal,
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          text_render_mode: "model_direct"
        })
      });
      if (!response.ok) {
        throw new Error(await apiErrorMessage(response));
      }
      if (cancelledRequestIdSetRef.current.has(requestId)) {
        return;
      }
      const job = (await response.json()) as JobSnapshot;
      taskStarted = true;
      upsertJobSnapshot(job);
      setActiveRequestId(job.request_id);
      setSelectedRequestId(job.request_id);
      if (selectedRequestIdRef.current === job.request_id) {
        setPendingImageRequestId("");
        setActiveView("nodes");
      }
    } catch (caught) {
      if (
        cancelledRequestIdSetRef.current.has(requestId) ||
        (caught instanceof DOMException && caught.name === "AbortError")
      ) {
        return;
      }
      const messageText = caught instanceof Error ? caught.message : "继续生成图片失败";
      setError(messageText);
      antdMessage.error(messageText);
    } finally {
      if (generationAbortControllerRef.current === abortController) {
        generationAbortControllerRef.current = null;
      }
      if (!taskStarted) {
        setIsGenerating(false);
        setActiveRequestId("");
      }
      setContinuingImageRequestId("");
    }
  }

  async function confirmAssetReview(decisions: Record<string, unknown>) {
    const requestId = selectedResult?.request_id;
    if (!requestId || isGenerating) {
      return;
    }

    let confirmed = false;
    setError("");
    setIsGenerating(true);
    setActiveRequestId(requestId);
    cancelledRequestIdSetRef.current.delete(requestId);
    const abortController = new AbortController();
    generationAbortControllerRef.current = abortController;

    try {
      const response = await fetch(`${apiBase}/api/generate/${requestId}/confirm-assets`, {
        method: "POST",
        signal: abortController.signal,
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          decisions,
          text_render_mode: "model_direct"
        })
      });
      if (!response.ok) {
        throw new Error(await apiErrorMessage(response));
      }
      if (cancelledRequestIdSetRef.current.has(requestId)) {
        return;
      }
      const job = (await response.json()) as JobSnapshot;
      upsertJobSnapshot(job);
      confirmed = true;
      if (selectedRequestIdRef.current === job.request_id) {
        setPendingImageRequestId("");
        manuallySelectedViewRef.current = true;
        setActiveView("nodes");
      }
      antdMessage.success("资产核验已应用");
    } catch (caught) {
      if (
        cancelledRequestIdSetRef.current.has(requestId) ||
        (caught instanceof DOMException && caught.name === "AbortError")
      ) {
        return;
      }
      const messageText = caught instanceof Error ? caught.message : "资产核验确认失败";
      setError(messageText);
      antdMessage.error(messageText);
    } finally {
      if (generationAbortControllerRef.current === abortController) {
        generationAbortControllerRef.current = null;
      }
      if (!confirmed) {
        setIsGenerating(false);
        setActiveRequestId("");
      }
    }
  }

  async function cancelImageGeneration() {
    const requestId = pendingImageRequestId || selectedResult?.request_id;
    if (!requestId || isGenerating) {
      return;
    }

    setError("");
    setIsGenerating(true);
    setActiveRequestId(requestId);
    setContinuingImageRequestId(requestId);

    try {
      const response = await fetch(`${apiBase}/api/generate/${requestId}/cancel-images`, {
        method: "POST"
      });
      if (!response.ok) {
        throw new Error(await apiErrorMessage(response));
      }
      const result = (await response.json()) as GenerateResponse;
      upsertAssistantResult(result);
      await fetchJobSnapshot(result.request_id);
      if (selectedRequestIdRef.current === result.request_id) {
        setPendingImageRequestId("");
        setActiveView("comic");
      }
    } catch (caught) {
      const messageText = caught instanceof Error ? caught.message : "取消图片生成失败";
      setError(messageText);
      antdMessage.error(messageText);
    } finally {
      setIsGenerating(false);
      setActiveRequestId("");
      setContinuingImageRequestId("");
    }
  }

  async function generateAssetImage(item: AssetImageItem) {
    const imageContinuationRunning = Boolean(continuingImageRequestId) || selectedJob?.panel_image_job.status === "running";
    const itemGenerationKey = assetGenerationKey(item);
    if (
      !selectedResult?.request_id ||
      !item.generationTarget ||
      imageContinuationRunning ||
      generatingAssetIdSetRef.current.has(itemGenerationKey)
    ) {
      return;
    }

    const requestId = selectedResult.request_id;
    let taskStarted = false;
    setError("");
    manuallySelectedViewRef.current = true;
    setActiveView("nodes");
    generatingAssetIdSetRef.current.add(itemGenerationKey);
    setGeneratingAssetIds(Array.from(generatingAssetIdSetRef.current));
    setActiveRequestId(requestId);

    try {
      const response = await fetch(`${apiBase}/api/generate/${requestId}/asset-image`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          asset_type: item.generationTarget.assetType,
          asset_id: item.generationTarget.assetId,
          variant: item.generationTarget.variant,
          form_id: item.generationTarget.formId || "",
          variant_id: item.generationTarget.variantId || "",
          force_regenerate: Boolean(item.imageUrl)
        })
      });
      if (!response.ok) {
        throw new Error(await apiErrorMessage(response));
      }
      const job = (await response.json()) as JobSnapshot;
      taskStarted = true;
      upsertJobSnapshot(job);
      setActiveRequestId(job.request_id);
      if (!job.running) {
        removeGeneratingAssetKey(job.target_asset_key || itemGenerationKey);
        await recoverGeneratedResult(job.result_id || job.request_id, selectedRequestIdRef.current === job.request_id);
      }
      antdMessage.success("资产图生成已开始");
    } catch (caught) {
      const messageText = friendlyImageError(caught instanceof Error ? caught.message : "资产图生成失败");
      setError(messageText);
      antdMessage.error(messageText);
    } finally {
      if (!taskStarted) {
        generatingAssetIdSetRef.current.delete(itemGenerationKey);
        setGeneratingAssetIds(Array.from(generatingAssetIdSetRef.current));
      }
      if (!taskStarted && !generatingAssetIdSetRef.current.size && !isGenerating) {
        setActiveRequestId("");
      }
    }
  }

  const selectedPanelJobRunning = Boolean(
    selectedResult &&
      (selectedJob?.panel_image_job.status === "running" ||
        continuingImageRequestId === selectedResult.request_id ||
        (activeRequestId === selectedResult.request_id &&
          progress?.stage_key === "image_generation" &&
          progress.status === "running"))
  );
  const selectedTextOrPanelRunning = selectedJob?.lifecycle === "planning" || selectedJob?.lifecycle === "generating_panels";
  const activeJob = activeRequestId ? jobSnapshots[activeRequestId] : null;
  const progressIsForSelectedResult = Boolean(progress && selectedResult?.request_id === progress.request_id);
  const progressPrefix = progressIsForSelectedResult ? "" : "后台生成 · ";
  const progressText =
    activeJob?.running
      ? `${progressPrefix}${activeJob.message}${activeJob.progress ? ` · ${activeJob.progress.elapsed_seconds}s` : ""}`
      : activeRequestId && progress
      ? `${progressPrefix}${progress.stage_name} · ${progress.detail} · ${progress.elapsed_seconds}s`
      : isGenerating
        ? "后台生成 · 正在连接后端进度..."
        : "";
  const currentConversationTitle = activeConversationGroup?.title || (selectedResult ? conversationDisplayTitle(selectedResult) : "");
  const nextSegmentIndex = activeConversationGroup
    ? Math.max(...activeConversationGroup.items.map((item) => item.segment_index || 1)) + 1
    : selectedResult?.segment_index
      ? selectedResult.segment_index + 1
      : 1;
  const conversationStatusText = currentConversationTitle
    ? `当前对话：${currentConversationTitle} · 继续第 ${nextSegmentIndex} 段`
    : "当前：新对话";

  return (
    <main className="flex h-screen overflow-hidden bg-[#ecebe6] text-ink">
      <aside className="hidden min-h-0 w-[292px] shrink-0 border-r border-line bg-[#f7f7f4] p-4 md:flex md:flex-col">
        <div className="mb-5 flex items-center gap-3 px-2">
          <div className="grid h-10 w-10 place-items-center rounded-lg bg-ink text-white">
            <Sparkles size={20} />
          </div>
          <div>
            <div className="text-base font-semibold">灵漫AI</div>
            <div className="text-xs text-[#74716a]">Comic Studio</div>
          </div>
        </div>

        <button
          type="button"
          onClick={startNewComic}
          className="mb-4 flex h-11 items-center justify-center gap-2 rounded-lg bg-ink px-4 text-sm font-medium text-white shadow-soft"
        >
          <Plus size={17} />
          新建对话
        </button>

        <nav className="space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.view;
            return (
              <button
                key={item.label}
                onClick={() => {
                  manuallySelectedViewRef.current = true;
                  setActiveView(item.view);
                }}
                className={`flex h-10 w-full items-center gap-3 rounded-lg px-3 text-sm ${
                  active ? "bg-white font-medium shadow-sm" : "text-[#625f58] hover:bg-white/70"
                }`}
              >
                <Icon size={17} />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="mt-6 flex shrink-0 items-center justify-between px-2 text-xs font-medium uppercase tracking-[0.18em] text-[#8b867a]">
          <span>历史对话</span>
          <Clock3 size={14} />
        </div>
        <div className="mt-2 min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
          {conversationHistoryGroups.length ? (
            conversationHistoryGroups.map((group) => {
              const groupActive = activeConversationId === group.conversation_id;
              return (
                <div key={group.conversation_id} className={`rounded-lg ${groupActive ? "bg-white/70" : ""}`}>
                  <div className="px-3 pb-1 pt-2">
                    <div className="truncate text-sm font-semibold">{group.title}</div>
                    <div className="mt-0.5 text-xs text-[#8a857b]">{group.items.length} 段连续漫画</div>
                  </div>
                  <div className="space-y-1 pb-1">
                    {group.items.map((item) => {
                      const active = selectedRequestId === item.request_id;
                      return (
                        <div
                          key={item.request_id}
                          className={`group relative ml-2 flex w-[calc(100%-0.5rem)] items-start gap-2 rounded-lg px-3 py-2 text-left ${
                            active ? "bg-white shadow-sm" : "hover:bg-white/70"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => openSavedResult(item.request_id)}
                            className="min-w-0 flex-1 text-left"
                          >
                            <div className="truncate text-sm font-medium">{item.title}</div>
                            <div className="mt-1 text-xs text-[#7b766d]">{historyMeta(item)}</div>
                          </button>
                          <button
                            type="button"
                            onClick={(event) => {
                              event.stopPropagation();
                              setOpenHistoryMenuId((current) => (current === item.request_id ? "" : item.request_id));
                            }}
                            className="grid h-7 w-7 shrink-0 place-items-center rounded-md text-[#625f58] opacity-70 hover:bg-[#f1eee7] hover:opacity-100 group-hover:opacity-100"
                            title="历史记录操作"
                          >
                            <MoreHorizontal size={16} />
                          </button>
                          {openHistoryMenuId === item.request_id ? (
                            <div className="absolute right-2 top-9 z-20 w-28 rounded-lg border border-line bg-white p-1 shadow-soft">
                              <button
                                type="button"
                                onClick={(event) => {
                                  event.stopPropagation();
                                  deleteSavedResult(item.request_id);
                                }}
                                className="flex h-8 w-full items-center gap-2 rounded-md px-2 text-sm text-[#b42318] hover:bg-[#fff1ef]"
                              >
                                <Trash2 size={15} />
                                删除
                              </button>
                            </div>
                          ) : null}
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })
          ) : (
            <div className="rounded-lg px-3 py-2 text-xs leading-5 text-[#7b766d]">
              暂无真实生成记录
            </div>
          )}
        </div>

        <div className="mt-3 shrink-0 space-y-1 border-t border-line pt-3">
          <button className="flex h-10 w-full items-center gap-3 rounded-lg px-3 text-sm text-[#625f58] hover:bg-white/70">
            <Settings size={17} />
            设置
          </button>
          <button className="flex h-10 w-full items-center gap-3 rounded-lg px-3 text-sm text-[#625f58] hover:bg-white/70">
            <PanelLeft size={17} />
            收起侧栏
          </button>
        </div>
      </aside>

      <section className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-16 shrink-0 items-center justify-between border-b border-line bg-[#f7f7f4]/86 px-4 backdrop-blur md:px-6">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <MessageSquareText size={18} />
              <h1 className="truncate text-base font-semibold">小说转连续漫画</h1>
            </div>
            <div className="mt-1 flex items-center gap-2 text-xs text-[#746f66]">
              <span className="rounded-full border border-line bg-white px-2 py-0.5">1024x1536</span>
              <span className="rounded-full border border-line bg-white px-2 py-0.5">安全检查未接入</span>
              <span className="max-w-[320px] truncate rounded-full border border-line bg-white px-2 py-0.5" title={conversationStatusText}>
                {conversationStatusText}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <label className="flex h-10 items-center gap-2 rounded-lg border border-line bg-white px-3 text-sm">
              <WandSparkles size={16} />
              <select
                value={style}
                onChange={(event) => setStyle(event.target.value)}
                className="bg-transparent outline-none"
              >
                <option>国漫电影感</option>
                <option>黑白漫画线稿</option>
                <option>二次元赛璐璐</option>
                <option>写实真人漫改</option>
              </select>
              <ChevronDown size={14} className="text-[#8a857b]" />
            </label>
	          </div>
        </header>

        <div
          className={`scrollbar-thin min-h-0 flex-1 overflow-y-auto ${
            activeView === "nodes" ? "px-2 py-2 md:px-3" : "px-4 py-5 md:px-8"
          }`}
        >
          <div
            className={`mx-auto flex min-h-full w-full flex-col ${
              activeView === "nodes" ? "max-w-none gap-2" : "max-w-6xl gap-5"
            }`}
          >
            <div className="flex-1">
              {activeView === "comic" ? (
                <ComicConversation
                  result={selectedResult}
                  isLoading={Boolean(openingHistoryRequestId && openingHistoryRequestId === selectedRequestId && !selectedResult)}
                  panelJobRunning={selectedPanelJobRunning}
                />
              ) : (
	                <NodeManagementView
	                  result={selectedResult}
                    onConfirmAssetReview={confirmAssetReview}
	                  onContinueImageGeneration={continueImageGeneration}
	                  onCancelImageGeneration={cancelImageGeneration}
	                    onGenerateAssetImage={generateAssetImage}
		                  isWaitingForImageApproval={selectedPanelJobRunning}
                    isBusy={Boolean(selectedTextOrPanelRunning || (isGenerating && activeRequestId === selectedResult?.request_id))}
                    panelJobRunning={selectedPanelJobRunning}
                    jobSnapshot={selectedJob}
	                    generatingAssetIds={generatingAssetIds}
		                />
              )}
            </div>

            <form
              onSubmit={submit}
              className="sticky bottom-0 z-10 bg-gradient-to-t from-[#ecebe6] via-[#ecebe6] to-transparent pb-2 pt-5"
            >
              <div className="rounded-2xl border border-line bg-white p-2 shadow-soft">
                <div className="flex h-11 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setInput(sampleText)}
                    className="grid h-9 w-9 shrink-0 place-items-center rounded-lg text-[#625f58] hover:bg-[#f1eee7]"
                    title="填入示例文本"
                  >
                    <PenLine size={16} />
                  </button>
	                  <input
	                    value={input}
	                    onChange={(event) => setInput(event.target.value)}
	                    placeholder={currentConversationTitle ? "粘贴下一段小说正文，按 Enter 继续当前对话" : "粘贴小说正文，按 Enter 生成新对话"}
	                    className="min-w-0 flex-1 border-0 bg-transparent px-1 text-sm outline-none placeholder:text-[#aaa59a]"
	                  />
                  {progressText ? (
                    <span className="hidden max-w-[360px] truncate rounded-md bg-[#f2efe8] px-2 py-1 text-xs text-[#625f58] lg:inline" title={progressText}>
                      {progressText}
                    </span>
                  ) : error ? (
                    <span className="hidden text-sm text-[#b42318] sm:inline">{error}</span>
                  ) : null}
                  {isGenerating && activeRequestId ? (
                    <button
                      type="button"
                      onClick={cancelCurrentGeneration}
                      disabled={isCancellingGeneration}
                      className="flex h-9 shrink-0 items-center gap-1 rounded-lg border border-[#f3b2aa] bg-[#fff5f3] px-3 text-sm font-medium text-[#b42318] disabled:cursor-not-allowed disabled:opacity-55"
                      title="终止漫画生成"
                    >
                      {isCancellingGeneration ? <Loader2 size={16} className="animate-spin" /> : <Trash2 size={16} />}
                      <span className="hidden sm:inline">终止</span>
                    </button>
                  ) : null}
                  <button
                    type="submit"
                    disabled={isGenerating || !input.trim()}
                    className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-ink text-white disabled:cursor-not-allowed disabled:opacity-45"
                    title="生成漫画"
                  >
                    {isGenerating ? <Loader2 size={17} className="animate-spin" /> : <Send size={17} />}
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      </section>
    </main>
  );
}

function ComicConversation({
  result,
  isLoading,
  panelJobRunning
}: {
  result: GenerateResponse | null;
  isLoading: boolean;
  panelJobRunning: boolean;
}) {
  if (isLoading) {
    return (
      <section className="rounded-xl border border-line bg-[#fbfaf7] p-5 shadow-soft">
        <div className="flex items-center gap-2 text-sm font-medium text-[#5b5750]">
          <Loader2 size={17} className="animate-spin" />
          正在读取历史漫画
        </div>
        <div className="mt-3 rounded-lg border border-dashed border-[#d8d3c8] bg-white px-4 py-8 text-sm text-[#746f66]">
          历史图片和分镜数据读取完成后会显示在这里。
        </div>
      </section>
    );
  }

  if (!result) {
    return (
      <section className="rounded-xl border border-line bg-[#fbfaf7] p-5 shadow-soft">
        <div className="flex items-center gap-2 text-sm font-medium text-[#5b5750]">
          <PenLine size={17} />
          当前没有真实漫画结果
        </div>
        <div className="mt-3 rounded-lg border border-dashed border-[#d8d3c8] bg-white px-4 py-8 text-sm text-[#746f66]">
          粘贴小说正文并生成后，这里只展示真实生成的漫画图片。
        </div>
      </section>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <ComicResult result={result} panelJobRunning={panelJobRunning} />
    </div>
  );
}

function ComicResult({ result, panelJobRunning }: { result: GenerateResponse; panelJobRunning: boolean }) {
  const imageSummary = summarizePanelImages(result, panelJobRunning);
  const downloadHref = `${apiBase}/api/result/${result.request_id}/download-panels`;

  return (
    <section className="rounded-xl border border-line bg-[#fbfaf7] p-5 shadow-soft">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm font-medium text-[#5b5750]">
          <BookOpen size={17} />
          连续漫画
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2 text-xs text-[#746f66]">
          {imageSummary.generated > 0 ? (
            <a
              href={downloadHref}
              className="inline-flex items-center gap-1 rounded-full border border-[#c9b99d] bg-white px-3 py-1 font-medium text-[#5b5750] transition hover:border-[#9f7d4f] hover:text-[#2f2b25]"
            >
              <Download size={14} />
              下载分镜图片
            </a>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full border border-line bg-[#f1eee8] px-3 py-1 text-[#9a9488]">
              <Download size={14} />
              暂无可下载图片
            </span>
          )}
          <span
            className={`rounded-full border px-3 py-1 ${
              imageSummary.running
                ? "border-[#d8c7a0] bg-[#fff8e8] text-[#7b5a00]"
                : imageSummary.awaitingConfirmation
                  ? "border-[#d8c7a0] bg-[#fffaf0] text-[#7b5a00]"
                  : imageSummary.failed
                    ? "border-[#f3c3bd] bg-[#fff1ef] text-[#9f2f24]"
                    : "border-line bg-white"
            }`}
            title={panelImageSummaryText(imageSummary)}
          >
            {panelImageSummaryText(imageSummary)}
          </span>
          <span className="rounded-full border border-line bg-white px-3 py-1">{result.panels.length} 分镜</span>
          <span className="rounded-full border border-line bg-white px-3 py-1">{result.pages.length} 页</span>
        </div>
      </div>
      <div className="mx-auto flex w-full max-w-[520px] flex-col overflow-hidden rounded-lg border border-[#d8d3c8] bg-white">
        {result.panels.map((panel) => {
          const imageFailed = panel.image_status === "failed" || panel.image_status === "skipped";
          const imagePending = (panel.image_status ?? "pending") === "pending";
          const pendingText = imageSummary.running ? `${panel.panel_id} 图片生成中：当前显示占位图` : `${panel.panel_id} 图片待生成：当前显示占位图`;
          return (
            <figure key={panel.panel_id} className="relative border-b border-[#d8d3c8] last:border-b-0">
              <ImageWithFallback
                src={panel.image_url}
                alt={panel.panel_id}
                className="comic-frame w-full object-contain"
                fallback={
                  <div className="comic-frame flex w-full flex-col justify-center bg-[#f1eee8] px-6 text-center text-sm leading-6 text-[#6f6a61]">
                    <div className="font-semibold">{panel.panel_id} 图片不可访问</div>
                    <div className="mt-2 text-xs text-[#8a857b]">
                      {truncate(panel.plot_content || panel.original_text || "历史图片链接已失效，保留分镜文本和生图提示词。", 120)}
                    </div>
                  </div>
                }
              />
                {imagePending ? (
                  <div className="absolute left-2 top-2 max-w-[calc(100%-1rem)] rounded-md border border-[#d8c7a0] bg-[#fff8e8]/95 px-2 py-1 text-xs leading-5 text-[#7b5a00] shadow-sm">
                    {pendingText}
                  </div>
                ) : null}
                {imageFailed ? (
                  <div className="absolute left-2 top-2 max-w-[calc(100%-1rem)] rounded-md border border-[#f3c3bd] bg-[#fff1ef]/95 px-2 py-1 text-xs leading-5 text-[#9f2f24] shadow-sm">
                    {panel.panel_id} 图片未生成：{truncate(panel.image_error || "图片接口未返回结果，当前保留占位图", 70)}
                  </div>
                ) : null}
            </figure>
          );
        })}
      </div>
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between rounded-lg border border-line bg-white px-3 py-3">
      <span className="text-sm text-[#625f58]">{label}</span>
      <span className="text-lg font-semibold">{value}</span>
    </div>
  );
}

function fallbackNodeTraces(result: GenerateResponse | null): NodeTrace[] {
  if (!result) {
    return [];
  }
  return [
    {
      key: "clean_text",
      name: "文本清洗",
      node_type: "local",
      status: "done",
      detail: "历史结果未记录节点 prompt",
      prompt: "",
      result: { cleaned_text: result.cleaned_text, resolved_text: result.resolved_text }
    },
    {
      key: "llm_assets",
      name: "基础资产识别",
      node_type: "llm",
      status: "done",
      detail: "历史结果未记录模型原始 payload",
      prompt: "",
      result: { characters: result.characters, locations: result.locations }
    },
    ...(result.story_plan
      ? [
          {
            key: "llm_story_plan",
            name: "漫画主线规划",
            node_type: "llm" as const,
            status: "done" as const,
            detail: "历史结果未记录模型原始 payload",
            prompt: "",
            result: { story_plan: result.story_plan }
          }
        ]
      : []),
    {
      key: "story_plan_beats",
      name: "beat + states",
      node_type: "local",
      status: "done",
      detail: "历史结果未记录 beat + states 详情",
      prompt: "",
      result: { beats: result.beats }
    },
    {
      key: "split_panels",
      name: "分镜结果",
      node_type: "local",
      status: "done",
      detail: "历史结果未记录模型原始 payload",
      prompt: "",
      result: { panels: result.panels }
    }
  ];
}

function compactNodeValue(value: unknown): unknown {
  if (typeof value === "string") {
    if (value.startsWith("data:image/")) {
      return `${value.slice(0, 64)}... [image data ${value.length} chars]`;
    }
    if (value.length > 1200) {
      return `${value.slice(0, 1200)}... [${value.length} chars]`;
    }
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => compactNodeValue(item));
  }
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, compactNodeValue(item)]));
  }
  return value;
}

function formatNodeResult(value: unknown) {
  if (value === null || value === undefined) {
    return "暂无结果";
  }
  return JSON.stringify(compactNodeValue(value), null, 2);
}

function formatFullNodeResult(value: unknown) {
  if (value === null || value === undefined) {
    return "暂无结果";
  }
  return JSON.stringify(value, null, 2);
}

function objectValue(value: unknown, key: string): unknown {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  return (value as Record<string, unknown>)[key];
}

function recordValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function arrayValue(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function stringValue(value: unknown): string {
  return typeof value === "string" ? value : "";
}

type DataLineageSection = {
  title: string;
  description: string;
  value: unknown;
};

type NodeDetailTab = "prompt" | "input" | "llm" | "backend" | "downstream";

const nodeDetailTabs = [
  { key: "prompt", label: "Prompt" },
  { key: "input", label: "输入变量" },
  { key: "llm", label: "LLM原始输出" },
  { key: "backend", label: "后端规范化/补充" },
  { key: "downstream", label: "传给下游" }
] satisfies Array<{ key: NodeDetailTab; label: string }>;

const storageTraceKeys = new Set(["conversation_memory_load", "conversation_asset_registry", "conversation_memory_update"]);

function isStorageTrace(trace: NodeTrace | undefined) {
  return Boolean(trace && storageTraceKeys.has(trace.key));
}

function nodeDetailTabsForTrace(trace: NodeTrace | undefined) {
  if (!isStorageTrace(trace)) {
    return nodeDetailTabs;
  }
  return [
    { key: "prompt", label: "Prompt" },
    { key: "input", label: "读前" },
    { key: "llm", label: "输入" },
    { key: "backend", label: "写后" },
    { key: "downstream", label: "传给下游" }
  ] satisfies Array<{ key: NodeDetailTab; label: string }>;
}

function nodeLineageSections(trace: NodeTrace, result: GenerateResponse | null): DataLineageSection[] {
  const llmPayload = objectValue(trace.result, "llm_payload");
  const backendAssets = objectValue(trace.result, "backend_normalized_assets");
  const registryMergeSummary = objectValue(trace.result, "merge_summary");
  const sectionsByKey: Record<string, DataLineageSection[]> = {
    conversation_memory_load: [
      {
        title: "读前",
        description: "读取对话记忆时，data/conversations/{conversation_id}.json 中的完整存储内容。",
        value: {
          memory_path: objectValue(trace.result, "memory_path"),
          stored_memory_before: objectValue(trace.result, "stored_memory_before") ?? trace.result
        }
      },
      {
        title: "输入",
        description: "本次读取对话记忆使用的 conversation_id、request_id 和段落编号。",
        value: objectValue(trace.result, "read_input") ?? {
          conversation_id: objectValue(trace.result, "conversation_id"),
          conversation_title: objectValue(trace.result, "conversation_title"),
          segment_index: objectValue(trace.result, "segment_index")
        }
      },
      {
        title: "写后",
        description: "本节点只读取记忆，不负责最终写回；这里显示读取节点结束后的存储内容。",
        value: {
          memory_path: objectValue(trace.result, "memory_path"),
          stored_memory_after: objectValue(trace.result, "stored_memory_after") ?? objectValue(trace.result, "stored_memory_before") ?? trace.result
        }
      },
      {
        title: "传给下游",
        description: "整理后的 conversation_context；传给指代消解、主线规划和分镜拆解，不传给基础资产识别。",
        value: objectValue(trace.result, "passed_downstream") ?? {
          conversation_context: objectValue(trace.result, "conversation_context") ?? "无"
        }
      }
    ],
    clean_text: [
      { title: "输入变量", description: "用户提交的原始小说文本。", value: "由前端表单提交，历史结果未保存完整原文。" },
      { title: "LLM原始输出", description: "本节点不调用大模型。", value: "无" },
      { title: "后端规范化/补充", description: "后端本地清洗和基础指代兜底。", value: trace.result },
      { title: "传给下游的最终变量", description: "传给指代消解节点的清洗文本。", value: { cleaned_text: result?.cleaned_text ?? "" } }
    ],
    llm_resolve: [
      { title: "输入变量", description: "来自文本清洗节点的 cleaned_text。", value: { cleaned_text: result?.cleaned_text ?? "" } },
      { title: "LLM原始输出", description: "指代消解模型直接返回的 JSON。", value: llmPayload ?? trace.result },
      { title: "后端规范化/补充", description: "后端取 resolved_text 作为后续全文。", value: { resolved_text: result?.resolved_text ?? objectValue(trace.result, "resolved_text") } },
      { title: "传给下游的最终变量", description: "传给基础资产识别和主线规划的 resolved_text。", value: { resolved_text: result?.resolved_text ?? "" } }
    ],
    llm_assets: [
      { title: "输入变量", description: "来自指代消解节点的 resolved_text。", value: { resolved_text: result?.resolved_text ?? "" } },
      { title: "LLM原始输出", description: "基础资产识别模型直接返回的 characters/locations。", value: llmPayload ?? trace.result },
      { title: "后端规范化/补充", description: "后端补临时 ID、needs_reference_image/reference_reason、参考图 prompt、地点层级和状态字段。", value: backendAssets ?? { characters: result?.characters ?? [], locations: result?.locations ?? [] } },
      { title: "传给下游的最终变量", description: "合并对话资产库并补齐参考图 prompt 后，传给主线规划、分镜拆解和资产图生成的最终资产。", value: backendAssets ?? { characters: result?.characters ?? [], locations: result?.locations ?? [] } }
    ],
    conversation_asset_registry: [
      {
        title: "读前",
        description: "合并前的完整对话资产库文件内容。",
        value: {
          registry_path: objectValue(trace.result, "registry_path"),
          before_counts: objectValue(trace.result, "before_counts"),
          stored_registry_before: objectValue(trace.result, "stored_registry_before") ?? "旧结果未记录完整读前资产库"
        }
      },
      {
        title: "输入",
        description: "基础资产识别节点输出的当前正文资产线索，以及本节点使用的合并规则。",
        value: objectValue(trace.result, "write_input") ?? objectValue(trace.result, "input_assets") ?? "无"
      },
      {
        title: "写后",
        description: "合并后写回的完整对话资产库，以及本次匹配/新增动作。",
        value: {
          registry_path: objectValue(trace.result, "registry_path"),
          after_counts: objectValue(trace.result, "after_counts"),
          merge_summary: registryMergeSummary,
          visual_variants: objectValue(registryMergeSummary, "visual_variants") ?? [],
          temporary_visual_states: objectValue(registryMergeSummary, "temporary_visual_states") ?? [],
          stored_registry_after: objectValue(trace.result, "stored_registry_after") ?? "旧结果未记录完整写后资产库"
        }
      },
      {
        title: "传给下游",
        description: "传给漫画主线规划和后续图片节点的稳定资产。",
        value: objectValue(trace.result, "passed_downstream") ?? objectValue(trace.result, "output_assets") ?? { characters: result?.characters ?? [], locations: result?.locations ?? [] }
      }
    ],
    conversation_memory_update: [
      {
        title: "读前",
        description: "写回本段结果前，data/conversations/{conversation_id}.json 中的完整对话记忆。",
        value: {
          memory_path: objectValue(trace.result, "memory_path"),
          stored_memory_before: objectValue(trace.result, "stored_memory_before") ?? "旧结果未记录完整读前记忆"
        }
      },
      {
        title: "输入",
        description: "本次准备写入对话记忆的段落摘要、结尾状态和 request_id。",
        value: objectValue(trace.result, "write_input") ?? {
          conversation_id: objectValue(trace.result, "conversation_id"),
          conversation_title: objectValue(trace.result, "conversation_title"),
          request_id: objectValue(trace.result, "request_id"),
          segment_index: objectValue(trace.result, "segment_index"),
          segment_summary: objectValue(trace.result, "segment_summary"),
          last_beat_state: objectValue(trace.result, "last_beat_state")
        }
      },
      {
        title: "写后",
        description: "写回后实际保存的完整对话记忆文件内容。",
        value: {
          memory_path: objectValue(trace.result, "memory_path"),
          stored_memory_after: objectValue(trace.result, "stored_memory_after") ?? trace.result
        }
      },
      {
        title: "传给下游",
        description: "本次写入会被下一段生成开始时的对话记忆读取节点使用。",
        value: objectValue(trace.result, "passed_downstream") ?? {
          segment_summary: objectValue(trace.result, "segment_summary"),
          last_beat_state: objectValue(trace.result, "last_beat_state")
        }
      }
    ],
    llm_story_plan: [
      { title: "输入变量", description: "resolved_text + 后端规范化后的角色/地点资产。", value: { resolved_text: result?.resolved_text ?? "", characters: result?.characters ?? [], locations: result?.locations ?? [] } },
      { title: "LLM原始输出", description: "漫画主线规划模型直接返回的剧情取舍和角色状态。", value: llmPayload ?? trace.result },
      { title: "后端规范化/补充", description: "后端解析 story_plan，并对齐字段结构。", value: { story_plan: result?.story_plan ?? objectValue(trace.result, "story_plan") } },
      { title: "传给下游的最终变量", description: "传给分镜拆解的 story_plan。", value: { story_plan: result?.story_plan ?? null } }
    ],
    split_panels: [
      {
        title: "输入变量",
        description: "单个 beat（summary/source_text/角色状态/地点状态）+ 当前可用资产。",
        value: {
          beat: objectValue(trace.result, "beat") ?? null,
          characters: result?.characters ?? [],
          locations: result?.locations ?? []
        }
      },
      { title: "LLM原始输出", description: "分镜拆解模型直接返回的 panels。", value: llmPayload ?? trace.result },
      { title: "后端规范化/补充", description: "后端补 panel_id、对齐 character_refs/location_ref、追加资产引用、清洗冲突。", value: trace.result },
      { title: "传给下游的最终变量", description: "传给图片生成节点的最终 panels。", value: { panels: result?.panels ?? [] } }
    ],
    image_generation: [
      { title: "输入变量", description: "最终 panels + 参考图资产 + text_render_mode。", value: { panels: result?.panels ?? [], text_render_mode: result?.text_render_mode ?? "model_direct" } },
      { title: "LLM原始输出", description: "图片模型不返回结构化 JSON；这里只记录调用结果。", value: "无结构化 JSON" },
      { title: "后端规范化/补充", description: "后端生成最终图片 prompt、调用图片模型、保存图片资源。", value: trace.result },
      { title: "传给下游的最终变量", description: "最终页面和分镜图片。", value: { pages: result?.pages ?? [], panels: result?.panels ?? [] } }
    ]
  };
  return sectionsByKey[trace.key] ?? [
    { title: "输入变量", description: "该节点未配置专用血缘视图。", value: "请查看 Prompt 面板和原始结果。" },
    { title: "LLM原始输出", description: trace.node_type === "llm" ? "模型直接返回内容。" : "本节点不调用大模型。", value: llmPayload ?? (trace.node_type === "llm" ? trace.result : "无") },
    { title: "后端规范化/补充", description: "当前节点保存的完整结果。", value: trace.result },
    { title: "传给下游的最终变量", description: "未配置专用最终变量摘要。", value: trace.result }
  ];
}

function NodeLineageView({ trace, result }: { trace: NodeTrace; result: GenerateResponse | null }) {
  const sections = nodeLineageSections(trace, result);
  return (
    <div className="min-h-0 flex-1 overflow-auto p-3">
      <div className="grid min-h-full gap-3 xl:grid-cols-2">
        {sections.map((section) => (
          <div key={section.title} className="flex min-h-[330px] min-w-0 flex-col rounded-md border border-line bg-[#fbfaf7]">
            <div className="border-b border-line px-3 py-2">
              <div className="text-xs font-semibold">{section.title}</div>
              <div className="mt-0.5 text-[11px] leading-4 text-[#625f58]">{section.description}</div>
            </div>
            <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-[12px] leading-5 text-[#34312e]">
              {section.title === "LLM原始输出" ? formatFullNodeResult(section.value) : formatNodeResult(section.value)}
            </pre>
          </div>
        ))}
      </div>
    </div>
  );
}

function AssetReviewPanel({
  trace,
  result,
  onConfirmAssetReview,
  disabled
}: {
  trace: NodeTrace;
  result: GenerateResponse | null;
  onConfirmAssetReview: (decisions: Record<string, unknown>) => void;
  disabled: boolean;
}) {
  const traceResult = recordValue(trace.result);
  const summary = recordValue(traceResult.merge_summary);
  const inputAssets = recordValue(traceResult.input_assets);
  const registryBefore = recordValue(traceResult.stored_registry_before);
  const existingCharacters = arrayValue(registryBefore.characters) as CharacterAsset[];
  const existingLocations = arrayValue(registryBefore.locations) as LocationAsset[];
  const inputCharacters = arrayValue(inputAssets.characters) as CharacterAsset[];
  const inputLocations = arrayValue(inputAssets.locations) as LocationAsset[];
  const characterChanges = arrayValue(summary.characters).map(recordValue);
  const locationChanges = arrayValue(summary.locations).map(recordValue);
  const awaitingAssetConfirmation = Boolean(result?.awaiting_asset_confirmation);
  const reviewConfirmed = trace.status === "done" && !awaitingAssetConfirmation;
  const reviewLocked = disabled || reviewConfirmed || !awaitingAssetConfirmation;
  const confirmButtonLabel = awaitingAssetConfirmation
    ? disabled
      ? "资产核验提交中"
      : "确认资产核验并继续"
    : reviewConfirmed
      ? "资产核验已确认"
      : "资产核验不可提交";

  const [characterTargets, setCharacterTargets] = useState<Record<number, string>>({});
  const [formTargets, setFormTargets] = useState<Record<string, string>>({});
  const [variantTargets, setVariantTargets] = useState<Record<string, string>>({});
  const [locationTargets, setLocationTargets] = useState<Record<number, string>>({});

  useEffect(() => {
    const nextCharacters: Record<number, string> = {};
    const nextForms: Record<string, string> = {};
    const nextVariants: Record<string, string> = {};
    const nextLocations: Record<number, string> = {};
    characterChanges.forEach((change, characterIndex) => {
      const target = stringValue(change.final_character_id) || stringValue(change.matched_character_id);
      nextCharacters[characterIndex] = change.action === "new_character" ? "new" : target || "new";
      arrayValue(change.forms).map(recordValue).forEach((formChange, formIndex) => {
        const formKey = `${characterIndex}:${formIndex}`;
        nextForms[formKey] = stringValue(formChange.final_form_id) || "new";
        arrayValue(formChange.visual_variants).map(recordValue).forEach((variantChange, variantIndex) => {
          const variantKey = `${characterIndex}:${formIndex}:${variantIndex}`;
          nextVariants[variantKey] = stringValue(variantChange.variant_id) || "new";
        });
      });
    });
    locationChanges.forEach((change, locationIndex) => {
      const target = stringValue(change.final_location_id) || stringValue(change.matched_location_id);
      nextLocations[locationIndex] = change.action === "new_location" ? "new" : target || "new";
    });
    setCharacterTargets(nextCharacters);
    setFormTargets(nextForms);
    setVariantTargets(nextVariants);
    setLocationTargets(nextLocations);
  }, [trace]);

  function selectedCharacter(characterIndex: number) {
    const target = characterTargets[characterIndex];
    return existingCharacters.find((character) => character.character_id === target);
  }

  function selectedForm(characterIndex: number, formIndex: number) {
    const character = selectedCharacter(characterIndex);
    const target = formTargets[`${characterIndex}:${formIndex}`];
    return character?.forms?.find((form) => form.form_id === target);
  }

  function buildDecisions() {
    return {
      characters: characterChanges.map((change, characterIndex) => {
        const characterTarget = characterTargets[characterIndex] || "new";
        return {
          character_index: characterIndex,
          action: characterTarget === "new" ? "new" : "match_existing",
          target_character_id: characterTarget === "new" ? "" : characterTarget,
          forms: arrayValue(change.forms).map(recordValue).map((formChange, formIndex) => {
            const formTarget = formTargets[`${characterIndex}:${formIndex}`] || "new";
            return {
              form_index: formIndex,
              action: formTarget === "new" ? "new" : "match_existing",
              target_form_id: formTarget === "new" ? "" : formTarget,
              visual_variants: arrayValue(formChange.visual_variants).map((_variantChange, variantIndex) => {
                const variantTarget = variantTargets[`${characterIndex}:${formIndex}:${variantIndex}`] || "new";
                return {
                  variant_index: variantIndex,
                  action: variantTarget === "new" ? "new" : "match_existing",
                  target_variant_id: variantTarget === "new" ? "" : variantTarget
                };
              })
            };
          })
        };
      }),
      locations: locationChanges.map((_change, locationIndex) => {
        const locationTarget = locationTargets[locationIndex] || "new";
        return {
          location_index: locationIndex,
          action: locationTarget === "new" ? "new" : "match_existing",
          target_location_id: locationTarget === "new" ? "" : locationTarget
        };
      })
    };
  }

  return (
    <div className="min-h-0 flex-1 overflow-auto bg-[#f7f4ee] p-3">
      <div className={`mb-3 rounded-md border px-3 py-2 text-xs leading-5 ${
        reviewConfirmed
          ? "border-[#b9d0c0] bg-[#eef8f0] text-[#245c36]"
          : "border-[#d8d3c8] bg-[#fffaf0] text-[#6b4e00]"
      }`}>
        <div className="font-semibold">{reviewConfirmed ? "资产核验已确认" : "资产匹配等待核验"}</div>
        <div className="mt-0.5">
          {reviewConfirmed
            ? "后续漫画规划、分镜拆解和图片节点会复用本节点确认后的资产结果。"
            : "确认前可以调整角色、形态、视觉版本和地点的匹配目标。"}
        </div>
      </div>
      <div className="grid gap-3 xl:grid-cols-[minmax(0,1.35fr)_minmax(360px,0.65fr)]">
        <section className="min-w-0 rounded-md border border-line bg-white">
          <div className="border-b border-line px-3 py-2">
            <div className="text-sm font-semibold">本次资产匹配</div>
            <div className="mt-0.5 text-xs leading-5 text-[#625f58]">逐项确认角色、形态、视觉版本和地点。选择“新建”时后端才会分配新 ID。</div>
          </div>
          <div className="space-y-3 p-3">
            {characterChanges.map((change, characterIndex) => {
              const inputCharacter = inputCharacters[characterIndex] || {};
              const selected = selectedCharacter(characterIndex);
              const forms = arrayValue(change.forms).map(recordValue);
              return (
                <div key={`character-${characterIndex}`} className="rounded-md border border-line bg-[#fbfaf7]">
                  <div className="border-b border-line px-3 py-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <div className="text-sm font-semibold">{stringValue((inputCharacter as CharacterAsset).name) || stringValue(change.input_name) || `输入角色 ${characterIndex + 1}`}</div>
                        <div className="mt-0.5 text-[11px] text-[#625f58]">自动：{stringValue(change.action)} → {stringValue(change.final_character_id) || "新建"}</div>
                      </div>
                      <select
                        value={characterTargets[characterIndex] || "new"}
                        disabled={reviewLocked}
                        onChange={(event) => {
                          const value = event.target.value;
                          setCharacterTargets((current) => ({ ...current, [characterIndex]: value }));
                        }}
                        className="h-8 rounded-md border border-line bg-white px-2 text-xs disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <option value="new">新建角色</option>
                        {existingCharacters.map((character) => (
                          <option key={character.character_id} value={character.character_id}>
                            {character.character_id} {character.name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="mt-1 text-[11px] leading-5 text-[#625f58]">证据：{JSON.stringify(objectValue(change.match, "evidence") ?? [])}</div>
                  </div>
                  <div className="space-y-2 p-3">
                    {forms.map((formChange, formIndex) => {
                      const formKey = `${characterIndex}:${formIndex}`;
                      const inputForm = (inputCharacter as CharacterAsset).forms?.[formIndex];
                      const selectedChar = selectedCharacter(characterIndex);
                      const selectedExistingForm = selectedForm(characterIndex, formIndex);
                      const variants = arrayValue(formChange.visual_variants).map(recordValue);
                      return (
                        <div key={formKey} className="rounded-md border border-line bg-white p-2">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="min-w-0">
                              <div className="text-xs font-semibold">形态：{inputForm?.form_name || stringValue(formChange.input_form_name) || `形态 ${formIndex + 1}`}</div>
                              <div className="mt-0.5 text-[11px] text-[#625f58]">{inputForm?.form_type || stringValue(formChange.input_form_type) || "form_type 未明确"} · 自动：{stringValue(formChange.action)} → {stringValue(formChange.final_form_id) || "新建"}</div>
                            </div>
                            <select
                              value={formTargets[formKey] || "new"}
                              disabled={reviewLocked || !selectedChar}
                              onChange={(event) => setFormTargets((current) => ({ ...current, [formKey]: event.target.value }))}
                              className="h-8 rounded-md border border-line bg-white px-2 text-xs disabled:cursor-not-allowed disabled:opacity-50"
                            >
                              <option value="new">新建形态</option>
                              {(selectedChar?.forms || []).map((form) => (
                                <option key={form.form_id} value={form.form_id}>
                                  {form.form_id} {form.form_name}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div className="mt-1 text-[11px] leading-5 text-[#625f58]">证据：{JSON.stringify(objectValue(formChange.match, "evidence") ?? [])}</div>
                          <div className="mt-2 space-y-1.5">
                            {variants.map((variantChange, variantIndex) => {
                              const variantKey = `${characterIndex}:${formIndex}:${variantIndex}`;
                              return (
                                <div key={variantKey} className="grid gap-2 rounded border border-line bg-[#fbfaf7] p-2 md:grid-cols-[minmax(0,1fr)_190px]">
                                  <div className="min-w-0 text-[11px] leading-5 text-[#4b4740]">
                                    <div className="font-semibold">视觉版本：{stringValue(variantChange.action)} → {stringValue(variantChange.variant_id) || "新建"}</div>
                                    <div className="truncate" title={stringValue(variantChange.outfit)}>服装/覆盖物：{stringValue(variantChange.outfit) || "原文未明确"}</div>
                                    <div className="truncate" title={stringValue(variantChange.hairstyle)}>头发：{stringValue(variantChange.hairstyle) || "原文未明确"}</div>
                                  </div>
                                  <select
                                    value={variantTargets[variantKey] || "new"}
                                    disabled={reviewLocked || !selectedExistingForm}
                                    onChange={(event) => setVariantTargets((current) => ({ ...current, [variantKey]: event.target.value }))}
                                    className="h-8 rounded-md border border-line bg-white px-2 text-xs disabled:cursor-not-allowed disabled:opacity-50"
                                  >
                                    <option value="new">新建视觉版本</option>
                                    {(selectedExistingForm?.visual_variants || []).map((variant) => (
                                      <option key={variant.variant_id} value={variant.variant_id}>
                                        {variant.variant_id} {variant.outfit || variant.hairstyle || "视觉版本"}
                                      </option>
                                    ))}
                                  </select>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}

            {locationChanges.map((change, locationIndex) => {
              const inputLocation = inputLocations[locationIndex] || {};
              return (
                <div key={`location-${locationIndex}`} className="rounded-md border border-line bg-[#fbfaf7] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold">地点：{stringValue((inputLocation as LocationAsset).name) || stringValue(change.input_name) || `输入地点 ${locationIndex + 1}`}</div>
                      <div className="mt-0.5 text-[11px] text-[#625f58]">自动：{stringValue(change.action)} → {stringValue(change.final_location_id) || "新建"}</div>
                    </div>
                    <select
                      value={locationTargets[locationIndex] || "new"}
                      disabled={reviewLocked}
                      onChange={(event) => setLocationTargets((current) => ({ ...current, [locationIndex]: event.target.value }))}
                      className="h-8 rounded-md border border-line bg-white px-2 text-xs disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      <option value="new">新建地点</option>
                      {existingLocations.map((location) => (
                        <option key={location.location_id} value={location.location_id}>
                          {location.location_id} {location.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="border-t border-line bg-white px-3 py-3">
            <button
              type="button"
              disabled={reviewLocked}
              onClick={() => onConfirmAssetReview(buildDecisions())}
              className="h-9 rounded-md bg-ink px-3 text-sm font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              {confirmButtonLabel}
            </button>
          </div>
        </section>

        <aside className="min-w-0 rounded-md border border-line bg-white">
          <div className="border-b border-line px-3 py-2">
            <div className="text-sm font-semibold">已有资产库</div>
            <div className="mt-0.5 text-xs text-[#625f58]">用于判断本次输入应该匹配到哪个角色、形态、视觉版本或地点。</div>
          </div>
          <div className="max-h-[900px] space-y-3 overflow-auto p-3">
            {existingCharacters.map((character) => (
              <div key={character.character_id} className="rounded-md border border-line bg-[#fbfaf7] p-2">
                <div className="text-xs font-semibold">{character.character_id} {character.name}</div>
                <div className="mt-1 text-[11px] leading-5 text-[#625f58]">别名：{character.aliases?.join("、") || "无"} · {character.role_type || "角色类型未明确"}</div>
                <div className="mt-2 space-y-2">
                  {(character.forms || []).map((form) => (
                    <div key={form.form_id} className="rounded border border-line bg-white p-2 text-[11px] leading-5">
                      <div className="font-semibold">{form.form_id} {form.form_name} / {form.form_type || "unknown"}</div>
                      <div className="text-[#625f58]">体态：{form.body_type || "原文未明确"}</div>
                      {(form.visual_variants || []).map((variant) => (
                        <div key={variant.variant_id} className="mt-1 rounded bg-[#f7f4ee] px-2 py-1">
                          <div className="font-semibold">{variant.variant_id}</div>
                          <div>服装/覆盖物：{variant.outfit || "原文未明确"}</div>
                          <div>头发：{variant.hairstyle || "原文未明确"}</div>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            ))}
            {existingLocations.map((location) => (
              <div key={location.location_id} className="rounded-md border border-line bg-[#fbfaf7] p-2 text-[11px] leading-5">
                <div className="text-xs font-semibold">{location.location_id} {location.name}</div>
                <div>视觉锚点：{location.visual_anchor || "原文未明确"}</div>
                <div>稳定元素：{location.stable_elements?.join("、") || "无"}</div>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}

function NodeDetailPanel({ trace, result, activeTab }: { trace: NodeTrace; result: GenerateResponse | null; activeTab: NodeDetailTab }) {
  if (activeTab === "prompt") {
    return (
      <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words p-4 text-[15px] leading-7 text-[#34312e]">
        {nodePromptText(trace)}
      </pre>
    );
  }

  const sections = nodeLineageSections(trace, result);
  const sectionByTab: Record<Exclude<NodeDetailTab, "prompt">, DataLineageSection> = {
    input: sections[0],
    llm: sections[1],
    backend: sections[2],
    downstream: sections[3]
  };
  const section = sectionByTab[activeTab];
  return (
    <div className="min-h-0 flex-1 overflow-auto p-4">
      <div className="mb-3 rounded-md border border-line bg-[#fbfaf7] px-3 py-2">
        <div className="text-sm font-semibold">{section.title}</div>
        <div className="mt-1 text-xs leading-5 text-[#625f58]">{section.description}</div>
      </div>
      <pre className="min-h-[620px] overflow-auto whitespace-pre-wrap break-words rounded-md border border-line bg-white p-4 font-mono text-[13px] leading-6 text-[#34312e]">
        {activeTab === "llm" && section.title === "LLM原始输出" ? formatFullNodeResult(section.value) : formatNodeResult(section.value)}
      </pre>
    </div>
  );
}

function nodeTypeLabel(type: NodeTrace["node_type"]) {
  if (type === "llm") {
    return "LLM";
  }
  if (type === "image") {
    return "图片";
  }
  return "本地";
}

function nodeStatusLabel(status: NodeTrace["status"]) {
  if (status === "running") {
    return "running";
  }
  return status === "done" ? "done" : "skipped";
}

function nodeStatusClass(status: NodeTrace["status"]) {
  if (status === "done") {
    return "bg-[#e8f6ed] text-[#217642]";
  }
  if (status === "running") {
    return "bg-[#eef4ff] text-[#174ea6]";
  }
  return "bg-[#fff3d8] text-[#9a6500]";
}

function nodePromptText(trace: NodeTrace | undefined) {
  if (!trace) {
    return "等待生成结果";
  }
  if (trace.prompt) {
    return trace.prompt;
  }
  if (trace.status === "running" && trace.node_type === "llm") {
    return "本节点正在调用大模型，prompt 和模型输出会在节点完成后展示。";
  }
  if (trace.node_type === "image") {
    return "图片节点使用每个分镜的 image_prompt；请在生成结果的 panels[*].image_prompt 中查看实际图片提示词。";
  }
  return "本地规则节点不调用大模型，没有 prompt。";
}

function buildAssetImageItems(result: GenerateResponse | null): AssetImageItem[] {
  if (!result) {
    return [];
  }

  const items: AssetImageItem[] = [];
  const seen = new Set<string>();
  const addItem = (item: AssetImageItem) => {
    if (seen.has(item.id)) {
      return;
    }
    seen.add(item.id);
    items.push(item);
  };
  const characterAssetKey = (characterId: string, formId?: string, variantId?: string) =>
    `character:${characterId}:${formId || "F001"}:${variantId || "V001"}`;

  for (const character of result.characters) {
    const referenceNeedLabel =
      character.needs_reference_image === undefined ? "未标记" : character.needs_reference_image ? "需要" : "不需要";
    const baseCharacterMeta = [
      `定妆:${referenceNeedLabel}`,
      character.gender && `性别:${character.gender}`,
      character.reference_reason && `原因:${character.reference_reason}`
    ].filter(Boolean).join("；");
    const forms = character.forms?.length
      ? character.forms
      : [{
          form_id: "F001",
          form_name: "基础形态",
          gender: character.gender,
          hair: character.hair,
          facial_features: character.facial_features,
          body_type: character.body_type,
          height: character.height,
          clothing: character.clothing,
          reference_image: character.reference_image,
          reference_prompt: character.reference_prompt,
          reference_status: character.reference_status,
          reference_error: character.reference_error
        }];
    const primaryFormId = forms[0]?.form_id || "F001";
    for (const form of forms) {
      const isPrimaryForm = form.form_id === primaryFormId;
      const variants = form.visual_variants?.length
        ? form.visual_variants
        : [{
            variant_id: "V001",
            outfit: form.clothing,
            hairstyle: form.hair,
            source_text: form.source_text,
            temporary: false,
            based_on_variant_id: "",
            reference_image: form.reference_image || (isPrimaryForm ? character.reference_image || "" : ""),
            reference_prompt: form.reference_prompt || (isPrimaryForm ? character.reference_prompt : ""),
            reference_status: form.reference_status || (isPrimaryForm ? character.reference_status : undefined),
            reference_error: form.reference_error || (isPrimaryForm ? character.reference_error : "")
          }];
      const formMeta = [
        baseCharacterMeta,
        form.form_type && `形态类型:${form.form_type}`,
        form.gender && `形态性别:${form.gender}`,
        form.age_appearance && `年龄感:${form.age_appearance}`,
        form.hair && `形态发型:${form.hair}`,
        form.facial_features && `形态五官:${form.facial_features}`,
        form.body_type && `形态体型:${form.body_type}`,
        form.clothing && `形态服装:${form.clothing}`,
        form.source_text && `依据:${form.source_text}`
      ].filter(Boolean).join("；");
      for (const visualVariant of variants) {
        const visualVariantLabel = [visualVariant.outfit, visualVariant.hairstyle].filter(Boolean).join(" / ") || form.form_name || visualVariant.variant_id;
        const variantMeta = [
          formMeta,
          visualVariant.outfit && `版本服装:${visualVariant.outfit}`,
          visualVariant.hairstyle && `版本发型:${visualVariant.hairstyle}`,
          visualVariant.based_on_variant_id && `基于:${visualVariant.based_on_variant_id}`,
          visualVariant.source_text && `版本依据:${visualVariant.source_text}`,
          visualVariant.temporary && "临时状态"
        ].filter(Boolean).join("；");
        addItem({
          id: `character:${character.character_id}:${form.form_id}:${visualVariant.variant_id}:full-body`,
          group: "角色基础",
          assetType: "character",
          title: `${character.character_id}/${form.form_id}/${visualVariant.variant_id} ${character.name} ${visualVariantLabel} 定妆`,
          subtitle: `${character.role_type} / ${form.form_name || "基础形态"}`,
          meta: truncate(variantMeta || "原文未明确", 92),
          imageUrl: visualVariant.reference_image || (visualVariant.variant_id === "V001" ? form.reference_image || (isPrimaryForm ? character.reference_image || "" : "") : ""),
          prompt: visualVariant.reference_prompt || (visualVariant.variant_id === "V001" ? form.reference_prompt || (isPrimaryForm ? character.reference_prompt : "") : ""),
          generationTarget: {
            assetType: "character",
            assetId: character.character_id,
            variant: "full_body",
            formId: form.form_id,
            variantId: visualVariant.variant_id
          },
          generationKey: characterAssetKey(character.character_id, form.form_id, visualVariant.variant_id),
          status: visualVariant.reference_status || (visualVariant.variant_id === "V001" ? form.reference_status || (isPrimaryForm ? character.reference_status : undefined) : undefined),
          error: visualVariant.reference_error || (visualVariant.variant_id === "V001" ? form.reference_error || (isPrimaryForm ? character.reference_error : "") : "")
        });
      }
    }
  }

  for (const location of result.locations) {
    const relation = location.location_hierarchy || "无地点层级";
    addItem({
      id: `location:${location.location_id}`,
      group: "地点基础",
      assetType: "location",
      title: `${location.location_id} ${location.name}`,
      subtitle: relation,
      meta: truncate(location.visual_anchor || "原文未明确", 92),
      imageUrl: location.reference_image || "",
      prompt: location.reference_prompt,
      generationTarget: { assetType: "location", assetId: location.location_id, variant: "base" },
      generationKey: `location:${location.location_id}`,
      status: location.reference_status,
      error: location.reference_error
    });
  }

  for (const snapshot of result.beat_asset_snapshots) {
    for (const state of snapshot.character_states) {
      if (!state.reference_image && state.reference_status !== "failed") {
        continue;
      }
      addItem({
        id: `character-state:${snapshot.beat_id}:${state.state_id}`,
        group: "角色状态",
        assetType: "character",
        title: `${state.state_id} ${state.name}`,
        subtitle: `${snapshot.beat_id} / ${state.inherited_from ? `沿用 ${state.inherited_from}` : "新状态"}`,
        meta: truncate(`服装:${state.clothing}；发型:${state.hair}；道具:${state.props.join("、") || "无"}`, 92),
        imageUrl: state.reference_image || "",
        status: state.reference_status,
        error: state.reference_error
      });
    }

    if (snapshot.location_state) {
      const state = snapshot.location_state;
      if (state.reference_image || state.reference_status === "failed") {
        addItem({
          id: `location-state:${snapshot.beat_id}:${state.state_id}`,
          group: "地点状态",
          assetType: "location",
          title: `${state.state_id} ${state.name}`,
          subtitle: `${snapshot.beat_id} / 时间=${state.time} / 天气=${state.weather}`,
          meta: truncate(`光线:${state.lighting}；${state.state_note || "beat 地点状态"}`, 92),
          imageUrl: state.reference_image || "",
          status: state.reference_status,
          error: state.reference_error
        });
      }
    }
  }

  for (const panel of result.panels) {
    for (const ref of panel.character_refs || []) {
      if (!ref.reference_image) {
        continue;
      }
      addItem({
        id: `panel-character:${panel.panel_id}:${ref.state_id}`,
        group: "分镜引用",
        assetType: "character",
        title: `${panel.panel_id} 引用 ${ref.name}${ref.form_name ? ` ${ref.form_name}` : ""}`,
        subtitle: `${ref.character_id} / ${ref.state_id}${ref.form_id ? ` / ${ref.form_id}` : ""}`,
        meta: truncate(`形态:${ref.form_name || ref.form_id || "未明确"}；视觉版本:${ref.variant_id || "未明确"}`, 92),
        imageUrl: ref.reference_image,
        status: "generated"
      });
    }

    const locationRef = panel.location_ref;
    if (locationRef?.reference_image) {
      addItem({
        id: `panel-location:${panel.panel_id}:${locationRef.state_id}`,
        group: "分镜引用",
        assetType: "location",
        title: `${panel.panel_id} 引用 ${locationRef.name}`,
        subtitle: `${locationRef.location_id} / ${locationRef.state_id}`,
        meta: truncate(locationRef.location_hierarchy || "无地点层级", 92),
        imageUrl: locationRef.reference_image,
        status: "generated"
      });
    }
  }

  return items;
}

function assetStatusLabel(item: AssetImageItem) {
  if (item.imageUrl) {
    return "已生成";
  }
  if (item.status === "failed") {
    return "失败";
  }
  if (item.status === "skipped") {
    return "跳过";
  }
  if (item.status === "pending") {
    return "待生成";
  }
  return "无图片";
}

function assetStatusClass(item: AssetImageItem) {
  if (item.imageUrl) {
    return "bg-[#e8f6ed] text-[#217642]";
  }
  if (item.status === "failed") {
    return "bg-[#fff1ef] text-[#9f2f24]";
  }
  if (item.status === "skipped") {
    return "bg-[#f1f0ec] text-[#625f58]";
  }
  return "bg-[#fff3d8] text-[#9a6500]";
}

function assetGroupLabel(group: AssetImageGroup) {
  return group;
}

function assetIcon(type: AssetImageItem["assetType"]) {
  return type === "character" ? <UserRound size={14} /> : <MapPin size={14} />;
}

function cacheBustedAssetImageUrl(item: AssetImageItem) {
  if (!item.imageUrl || !item.cacheKey || item.imageUrl.startsWith("data:")) {
    return item.imageUrl;
  }
  return `${item.imageUrl}${item.imageUrl.includes("?") ? "&" : "?"}v=${encodeURIComponent(item.cacheKey)}`;
}

function assetGenerationKey(item: AssetImageItem) {
  return item.generationKey || item.id;
}

function AssetImageGallery({
  items,
  onGenerateAssetImage,
  generatingAssetIds,
  assetGenerationBlocked
}: {
  items: AssetImageItem[];
  onGenerateAssetImage: (item: AssetImageItem) => void;
  generatingAssetIds: string[];
  assetGenerationBlocked: boolean;
}) {
  const groups: AssetImageGroup[] = ["角色基础", "地点基础", "角色状态", "地点状态", "分镜引用"];
  const generatedCount = items.filter((item) => Boolean(item.imageUrl)).length;
  const generatingAssetIdSet = useMemo(() => new Set(generatingAssetIds), [generatingAssetIds]);

  return (
    <div className="border-t border-line bg-[#fbfaf7] px-5 py-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <ImageIcon size={16} />
          资产图
        </div>
        <div className="text-xs text-[#625f58]">
          {generatedCount}/{items.length} 张已生成
        </div>
      </div>

      {items.length ? (
        <div className="max-h-[620px] space-y-4 overflow-y-auto pr-1">
          {groups.map((group) => {
            const groupItems = items.filter((item) => item.group === group);
            if (!groupItems.length) {
              return null;
            }
            return (
              <div key={group}>
                <div className="mb-2 flex items-center justify-between text-xs font-semibold text-[#625f58]">
                  <span>{assetGroupLabel(group)}</span>
                  <span>{groupItems.filter((item) => Boolean(item.imageUrl)).length}/{groupItems.length}</span>
                </div>
                <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
                  {groupItems.map((item) => {
                    const canShowAssetButton = Boolean(item.generationTarget);
                    const imageUrl = cacheBustedAssetImageUrl(item);
                    const itemGenerationKey = assetGenerationKey(item);
                    const assetButtonDisabled = assetGenerationBlocked || generatingAssetIdSet.has(itemGenerationKey);
                    const assetButtonLabel = generatingAssetIdSet.has(itemGenerationKey)
                        ? "生成中"
                        : item.imageUrl
                          ? "重新生成图片"
                          : "生成图片";
                    return (
                    <div key={item.id} className="overflow-hidden rounded-lg border border-line bg-white">
                      <div className="relative aspect-[3/4] bg-[#f1eee8]">
                        {imageUrl ? (
                          <ImageWithFallback
                            src={imageUrl}
                            alt={item.title}
                            loading="lazy"
                            className="h-full w-full object-contain"
                            fallback={
                              <div className="flex h-full items-center justify-center px-4 text-center text-xs leading-5 text-[#8a857b]">
                                {item.error ? truncate(friendlyImageError(item.error), 100) : "资产图片链接不可访问"}
                              </div>
                            }
                          />
                        ) : (
                          <div className="flex h-full items-center justify-center px-4 text-center text-xs leading-5 text-[#8a857b]">
                            {item.error ? truncate(friendlyImageError(item.error), 100) : "暂无资产图"}
                          </div>
                        )}
                        <span className={`absolute left-2 top-2 rounded px-1.5 py-0.5 text-[11px] ${assetStatusClass(item)}`}>
                          {assetStatusLabel(item)}
                        </span>
                      </div>
                      <div className="p-3">
                        <div className="flex items-center gap-1.5 text-sm font-semibold">
                          {assetIcon(item.assetType)}
                          <span className="min-w-0 truncate">{item.title}</span>
                        </div>
                        <div className="mt-1 truncate text-xs text-[#625f58]">{item.subtitle}</div>
                        <div className="mt-2 min-h-[36px] text-xs leading-5 text-[#4a4540]">{item.meta}</div>
                        {canShowAssetButton ? (
                          <button
                            type="button"
                            onClick={() => onGenerateAssetImage(item)}
                            disabled={assetButtonDisabled}
                            className="mt-2 flex h-8 w-full items-center justify-center gap-1.5 rounded-md bg-ink px-2 text-xs font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            {generatingAssetIdSet.has(itemGenerationKey) ? <Loader2 size={13} className="animate-spin" /> : <WandSparkles size={13} />}
                            {assetButtonLabel}
                          </button>
                        ) : null}
                        {item.prompt || item.group === "角色基础" || item.group === "地点基础" ? (
                          <details className="mt-2 rounded-md border border-line bg-[#fbfaf7]">
                            <summary className="cursor-pointer px-2 py-1.5 text-xs font-medium text-[#625f58]">
                              查看生图提示词
                            </summary>
                            <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words border-t border-line px-2 py-2 text-[11px] leading-5 text-[#3f3a34]">{item.prompt || "暂无记录。旧结果可能没有保存资产参考图提示词。"}</pre>
                          </details>
                        ) : null}
                      </div>
                    </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="rounded-lg border border-line bg-white px-4 py-5 text-sm text-[#625f58]">
          当前结果还没有可展示的角色或地点资产图。
        </div>
      )}
    </div>
  );
}

function NodeManagementView({
  result,
  onConfirmAssetReview,
  onContinueImageGeneration,
  onCancelImageGeneration,
  onGenerateAssetImage,
  isWaitingForImageApproval,
  isBusy,
  panelJobRunning,
  jobSnapshot,
  generatingAssetIds
}: {
  result: GenerateResponse | null;
  onConfirmAssetReview: (decisions: Record<string, unknown>) => void;
  onContinueImageGeneration: () => void;
  onCancelImageGeneration: () => void;
  onGenerateAssetImage: (item: AssetImageItem) => void;
  isWaitingForImageApproval: boolean;
  isBusy: boolean;
  panelJobRunning: boolean;
  jobSnapshot: JobSnapshot | null;
  generatingAssetIds: string[];
}) {
  const [selectedNodeKey, setSelectedNodeKey] = useState("");
  const [hasManuallySelectedNode, setHasManuallySelectedNode] = useState(false);
  const [activeDetailTab, setActiveDetailTab] = useState<NodeDetailTab>("prompt");
  const nodeTraces = useMemo(() => {
    const traces = result?.node_traces?.length ? result.node_traces : fallbackNodeTraces(result);
    return traces;
  }, [result]);
  useEffect(() => {
    setHasManuallySelectedNode(false);
    setSelectedNodeKey("");
    setActiveDetailTab("prompt");
  }, [result?.request_id]);
  useEffect(() => {
    if (!nodeTraces.length) {
      return;
    }
    if (selectedNodeKey && nodeTraces.some((trace) => trace.key === selectedNodeKey)) {
      return;
    }
    if (hasManuallySelectedNode) {
      return;
    }
    if (
      (result?.awaiting_asset_confirmation || result?.awaiting_image_confirmation) &&
      nodeTraces.some((trace) => trace.key === "asset_review")
    ) {
      setSelectedNodeKey("asset_review");
      return;
    }
    if (result?.awaiting_image_confirmation && nodeTraces.some((trace) => trace.key === "image_generation")) {
      setSelectedNodeKey("image_generation");
      return;
    }
    setSelectedNodeKey(nodeTraces[nodeTraces.length - 1].key);
  }, [hasManuallySelectedNode, nodeTraces, result?.awaiting_asset_confirmation, result?.awaiting_image_confirmation, selectedNodeKey]);
  const selectedTrace = nodeTraces.find((trace) => trace.key === selectedNodeKey) ?? nodeTraces[0];
  const llmCount = nodeTraces.filter((trace) => trace.node_type === "llm").length;
  const skippedCount = nodeTraces.filter((trace) => trace.status === "skipped").length;
  const assetImageItems = useMemo(() => buildAssetImageItems(result), [result]);
  const generatedAssetImageCount = assetImageItems.filter((item) => Boolean(item.imageUrl)).length;
  const assetReviewTrace = nodeTraces.find((trace) => trace.key === "asset_review");
  const assetReviewConfirmed = Boolean(assetReviewTrace && assetReviewTrace.status === "done" && !result?.awaiting_asset_confirmation);
  const panelImageSummary = summarizePanelImages(result, panelJobRunning);
  const panelJob = jobSnapshot?.panel_image_job;
  const assetJob = jobSnapshot?.asset_image_job;
  const retryConfirmation = result?.image_confirmation_reason === "retry";
  const confirmationTitle = retryConfirmation ? "图片生成失败，等待确认" : "图片节点等待确认";
  const confirmationDetail = retryConfirmation
    ? panelJob?.message || result?.image_confirmation_detail || "图片生成失败，是否重新调用 API 继续生成？"
    : `文本节点已经完成。${panelJob?.message || panelImageSummaryText(panelImageSummary)}，是否继续调用图片模型生成分镜图？`;
  const cancelLabel = retryConfirmation ? "停止流程" : "不同意";
  const continueLabel = panelImageSummary.running ? "生成中" : retryConfirmation ? "重新调用 API" : "同意继续";

  return (
    <section className="overflow-hidden rounded-lg border border-line bg-[#fbfaf7] shadow-soft">
      <div className="border-b border-line bg-white px-3 py-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold">
            <GitBranch size={11} />
            节点管理
          </div>
          <div className="flex gap-1 text-[10px] text-[#625f58]">
            {result?.request_id ? (
              <span className="max-w-[150px] truncate rounded border border-line bg-[#f7f4ee] px-1.5 py-0.5" title={`${result.request_id} · ${result.title}`}>
                {result.request_id.slice(0, 8)}
              </span>
            ) : null}
            <span className="rounded border border-line bg-[#f7f4ee] px-1.5 py-0.5">{nodeTraces.length} 节点</span>
            <span className="rounded border border-line bg-[#f7f4ee] px-1.5 py-0.5">{llmCount} LLM</span>
            <span className="rounded border border-line bg-[#f7f4ee] px-1.5 py-0.5">{generatedAssetImageCount} 资产图</span>
            <span className="rounded border border-line bg-[#f7f4ee] px-1.5 py-0.5">{skippedCount} 跳过</span>
          </div>
        </div>
      </div>
      {result?.awaiting_asset_confirmation ? (
        <div className="border-b border-[#b9d0c0] bg-[#eef8f0] px-5 py-4">
          <div className="text-sm font-semibold text-[#245c36]">资产匹配等待核验</div>
          <div className="mt-1 text-sm leading-6 text-[#2f6b42]">
            请在资产匹配核验节点检查本次角色、形态、视觉版本和地点的匹配结果；确认后才会写入对话资产库并继续漫画规划。
          </div>
        </div>
      ) : null}
      {assetReviewConfirmed ? (
        <div className="border-b border-[#b9d0c0] bg-[#eef8f0] px-5 py-3">
          <div className="text-sm font-semibold text-[#245c36]">资产核验已确认</div>
          <div className="mt-1 text-sm leading-6 text-[#2f6b42]">
            后续漫画规划和分镜拆解会继续显示在下面的节点列表中，并复用本次人工确认后的资产结果。
          </div>
        </div>
      ) : null}
      {panelImageSummary.running ? (
        <div className="border-b border-[#d8d3c8] bg-[#fff8e8] px-5 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-sm font-semibold text-[#6b4e00]">分镜图片生成中</div>
              <div className="mt-1 text-sm leading-6 text-[#7b5a00]">{panelJob?.message || panelImageSummaryText(panelImageSummary)}</div>
            </div>
            <Loader2 size={18} className="animate-spin text-[#7b5a00]" />
          </div>
        </div>
      ) : null}
      {assetJob?.status === "running" ? (
        <div className="border-b border-[#cad7ec] bg-[#f1f6ff] px-5 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-sm font-semibold text-[#174ea6]">资产参考图生成中</div>
              <div className="mt-1 text-sm leading-6 text-[#2456a6]">{assetJob.message}</div>
            </div>
            <Loader2 size={18} className="animate-spin text-[#174ea6]" />
          </div>
        </div>
      ) : null}
      {result?.awaiting_image_confirmation ? (
        <div className="border-b border-[#d8d3c8] bg-[#fdf7ea] px-5 py-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
	            <div>
	              <div className="text-sm font-semibold text-[#6b4e00]">{confirmationTitle}</div>
	              <div className="mt-1 text-sm leading-6 text-[#7b5a00]">
	                {confirmationDetail}
	              </div>
	            </div>
            <div className="flex gap-2">
	              <button
	                type="button"
	                onClick={onCancelImageGeneration}
	                disabled={isWaitingForImageApproval || isBusy}
		                className="h-9 rounded-lg border border-[#d8c7a0] bg-white px-3 text-sm text-[#6b4e00] hover:bg-[#fffaf0] disabled:cursor-not-allowed disabled:opacity-50"
		              >
	                {cancelLabel}
	              </button>
	              <button
	                type="button"
	                onClick={onContinueImageGeneration}
	                disabled={isWaitingForImageApproval || isBusy}
		                className="h-9 rounded-lg bg-ink px-3 text-sm text-white disabled:cursor-not-allowed disabled:opacity-50"
		              >
	                {continueLabel}
	              </button>
            </div>
          </div>
        </div>
      ) : null}

      {selectedTrace ? (
        <div className="grid min-h-[calc(100vh-170px)] lg:grid-cols-[168px_minmax(0,1fr)]">
          <aside className="border-b border-line bg-white lg:border-b-0 lg:border-r">
            <div className="border-b border-line px-2 py-1.5 text-[10px] font-semibold uppercase text-[#8a857b]">Pipeline</div>
            <div className="max-h-[calc(100vh-190px)] overflow-y-auto p-1.5">
              {nodeTraces.map((trace) => {
                const active = trace.key === selectedTrace.key;
                return (
                  <button
                    key={trace.key}
                    type="button"
                    onClick={() => {
                      setHasManuallySelectedNode(true);
                      setSelectedNodeKey(trace.key);
                      setActiveDetailTab("prompt");
                    }}
                    className={`mb-1 w-full rounded-md border px-1.5 py-1.5 text-left transition ${
                      active ? "border-[#2563eb] bg-[#eef4ff]" : "border-line bg-[#fbfaf7] hover:bg-[#f4f1ea]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate text-xs font-semibold">{trace.name}</span>
                      <span
                        className={`shrink-0 rounded px-1 py-0 text-[8px] ${nodeStatusClass(trace.status)}`}
                      >
                        {nodeStatusLabel(trace.status)}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-1 text-[10px] leading-none text-[#625f58]">
                      <span className="rounded bg-white px-0.5 py-0 text-[8px]">{nodeTypeLabel(trace.node_type)}</span>
                      <span className="truncate">{trace.key}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>

          <div className="min-w-0">
            <div className="border-b border-line bg-[#f7f4ee] px-3 py-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-sm font-semibold">{selectedTrace.name}</div>
                  <div className="mt-0.5 text-xs leading-5 text-[#625f58]">{selectedTrace.detail}</div>
                </div>
                <span className="rounded border border-line bg-white px-1.5 py-0.5 text-[10px]">{nodeTypeLabel(selectedTrace.node_type)}</span>
              </div>
            </div>

            <div className="p-2">
              <div className="flex h-[min(84vh,1040px)] min-h-[760px] min-w-0 flex-col rounded-lg border border-line bg-white">
                <div className="border-b border-line px-3 py-2">
                  <div className="flex flex-wrap gap-1.5">
                    {nodeDetailTabsForTrace(selectedTrace).map((tab) => {
                      const active = tab.key === activeDetailTab;
                      return (
                        <button
                          key={tab.key}
                          type="button"
                          onClick={() => setActiveDetailTab(tab.key)}
                          className={`h-8 rounded-md border px-2.5 text-xs font-medium transition ${
                            active ? "border-[#2563eb] bg-[#eef4ff] text-[#174ea6]" : "border-line bg-[#fbfaf7] text-[#625f58] hover:bg-[#f4f1ea]"
                          }`}
                        >
                          {tab.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
                {selectedTrace.key === "asset_review" ? (
                  <AssetReviewPanel
	                    trace={selectedTrace}
	                    result={result}
	                    onConfirmAssetReview={onConfirmAssetReview}
	                    disabled={isWaitingForImageApproval || isBusy}
	                  />
                ) : (
                  <NodeDetailPanel trace={selectedTrace} result={result} activeTab={activeDetailTab} />
                )}
              </div>
            </div>

            <AssetImageGallery
	              items={assetImageItems}
	              onGenerateAssetImage={onGenerateAssetImage}
	              generatingAssetIds={generatingAssetIds}
	              assetGenerationBlocked={isWaitingForImageApproval || Boolean(result?.awaiting_asset_confirmation)}
	            />

            <div className="grid grid-cols-2 gap-3 border-t border-line bg-[#fbfaf7] p-5 md:grid-cols-3">
              <Metric label="角色资产" value={String(result?.characters.length ?? 0)} />
              <Metric label="地点资产" value={String(result?.locations.length ?? 0)} />
              <Metric label="分镜数量" value={String(result?.panels.length ?? 0)} />
            </div>
          </div>
        </div>
      ) : (
        <div className="flex min-h-[420px] items-center justify-center px-6 text-sm text-[#625f58]">
          生成一次漫画后可查看节点 prompt 和节点输出。
        </div>
      )}
    </section>
  );
}
