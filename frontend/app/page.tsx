"use client";

import {
  BookOpen,
  ChevronDown,
  Clock3,
  FileText,
  GitBranch,
  Loader2,
  MessageSquareText,
  MoreHorizontal,
  PanelLeft,
  PenLine,
  Plus,
  Send,
  Settings,
  Sparkles,
  Trash2,
  WandSparkles
} from "lucide-react";
import { App as AntdAppHook } from "antd";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";

type PipelineStep = {
  key: string;
  name: string;
  status: "done" | "skipped";
  detail: string;
};

type CharacterAsset = {
  character_id: string;
  name: string;
  role_type: string;
  appearance: string;
  state: string;
  reference_image?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
};

type LocationAsset = {
  location_id: string;
  name: string;
  visual_anchor: string;
  mutable_factors: string[];
  reference_image?: string;
  reference_status?: "pending" | "generated" | "failed" | "skipped";
  reference_error?: string;
};

type CharacterRef = {
  character_id: string;
  state_id: string;
  name: string;
  reference_image?: string;
  action: string;
  expression: string;
};

type LocationRef = {
  location_id: string;
  state_id: string;
  name: string;
  reference_image?: string;
};

type DisplayText = {
  text: string;
  text_type: "dialogue" | "monologue" | "narration" | "emotion" | "sfx";
  speaker: string;
  placement_hint: string;
};

type PanelUnit = {
  panel_id: string;
  scene_id: string;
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

type SceneCharacterState = {
  character_id: string;
  state_id: string;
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

type SceneLocationState = {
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

type SceneAssetSnapshot = {
  scene_id: string;
  character_states: SceneCharacterState[];
  location_state: SceneLocationState | null;
};

type SceneUnit = {
  scene_id: string;
  scene_text: string;
  summary: string;
};

type ComicPage = {
  page_id: string;
  page_size: string;
  panels: PanelUnit[];
};

type GenerateResponse = {
  request_id: string;
  generated_at: string;
  title: string;
  skipped_safety_check: boolean;
  pipeline: PipelineStep[];
  cleaned_text: string;
  resolved_text: string;
  characters: CharacterAsset[];
  locations: LocationAsset[];
  scenes: SceneUnit[];
  scene_asset_snapshots: SceneAssetSnapshot[];
  panels: PanelUnit[];
  pages: ComicPage[];
};

type ResultSummary = {
  request_id: string;
  generated_at: string;
  title: string;
  panel_count: number;
  generated_count: number;
  failed_count: number;
  skipped_count: number;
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

const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8001";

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

function resultToSummary(result: GenerateResponse): ResultSummary {
  return {
    request_id: result.request_id,
    generated_at: result.generated_at,
    title: result.title,
    panel_count: result.panels.length,
    generated_count: result.panels.filter((panel) => panel.image_status === "generated").length,
    failed_count: result.panels.filter((panel) => panel.image_status === "failed").length,
    skipped_count: result.panels.filter((panel) => panel.image_status === "skipped").length
  };
}

function historyMeta(item: ResultSummary) {
  const failedPart = item.failed_count ? `，失败 ${item.failed_count}` : "";
  return `${item.generated_count}/${item.panel_count} 张已生成${failedPart}`;
}

function historySortTime(item: ResultSummary) {
  const timestamp = Date.parse(item.generated_at);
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

function mediaUrl(url: string) {
  if (url.startsWith("/api/")) {
    return `${apiBase}${url}`;
  }
  return url;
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
  const [promptDraft, setPromptDraft] = useState(
    "小说清洗节点prompt\n- 删除广告、作者有话说、站外链接、章节跳转等无关内容。\n- 保留小说正文，不改写剧情，不新增内容。\n\n角色信息提取prompt\n- 提取真实出现的人物角色。\n- 输出姓名、角色类型、外观锚点、当前状态。\n- 不把群体称呼和无法确认的指代创建为角色。"
  );
  const [messages, setMessages] = useState<Message[]>([]);
  const [resultHistory, setResultHistory] = useState<ResultSummary[]>([]);
  const [openHistoryMenuId, setOpenHistoryMenuId] = useState("");
  const [selectedRequestId, setSelectedRequestId] = useState("");
  const [openingHistoryRequestId, setOpeningHistoryRequestId] = useState("");
  const historyOpenTokenRef = useRef(0);

  const latestResult = useMemo(() => {
    const found = [...messages].reverse().find((message) => message.role === "assistant");
    return found?.role === "assistant" ? found.result : null;
  }, [messages]);

  const selectedResult = useMemo(() => {
    if (!selectedRequestId) {
      return latestResult;
    }
    const found = [...messages]
      .reverse()
      .find((message) => message.role === "assistant" && message.result.request_id === selectedRequestId);
    return found?.role === "assistant" ? found.result : null;
  }, [messages, selectedRequestId, latestResult]);

  function upsertAssistantResult(result: GenerateResponse) {
    setResultHistory((current) => {
      const nextSummary = resultToSummary(result);
      return mergeHistoryItem(current, nextSummary);
    });
    setMessages((current) => {
      const existingIndex = current.findIndex(
        (message) => message.role === "assistant" && message.result.request_id === result.request_id
      );
      const nextAssistant: Message = {
        id: existingIndex >= 0 ? current[existingIndex].id : crypto.randomUUID(),
        role: "assistant",
        content: `${result.title} 已生成 ${result.panels.filter((panel) => panel.image_status === "generated").length}/${result.panels.length} 张图片`,
        createdAt: existingIndex >= 0 ? current[existingIndex].createdAt : formatTime(),
        result
      };
      if (existingIndex < 0) {
        return [...current, nextAssistant];
      }
      return current.map((message, index) => (index === existingIndex ? nextAssistant : message));
    });
  }

  async function openSavedResult(requestId: string) {
    const openToken = historyOpenTokenRef.current + 1;
    historyOpenTokenRef.current = openToken;
    setSelectedRequestId(requestId);
    setOpeningHistoryRequestId(requestId);
    setOpenHistoryMenuId("");
    setActiveView("comic");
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
    try {
      const response = await fetch(`${apiBase}/api/result/${requestId}`, {
        method: "DELETE"
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      setResultHistory((current) => current.filter((item) => item.request_id !== requestId));
      setMessages((current) =>
        current.filter((message) => message.role !== "assistant" || message.result.request_id !== requestId)
      );
      if (activeRequestId === requestId) {
        setActiveRequestId("");
        setIsGenerating(false);
        setProgress(null);
      }
      if (selectedRequestId === requestId) {
        setSelectedRequestId("");
      }
      if (openingHistoryRequestId === requestId) {
        setOpeningHistoryRequestId("");
      }
      setOpenHistoryMenuId("");
      antdMessage.success("历史记录已删除");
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
    setActiveRequestId("");
    setSelectedRequestId("");
    setOpeningHistoryRequestId("");
    setIsGenerating(false);
    setOpenHistoryMenuId("");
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
          return;
        }

        const latest = history[0];
        const resultResponse = await fetch(`${apiBase}/api/result/${latest.request_id}`, {
          cache: "no-store"
        });
        if (!resultResponse.ok || cancelled) {
          return;
        }
        const result = (await resultResponse.json()) as GenerateResponse;
        upsertAssistantResult(result);
        setSelectedRequestId((current) => current || result.request_id);

        const progressResponse = await fetch(`${apiBase}/api/progress/${latest.request_id}`, {
          cache: "no-store"
        });
        if (!progressResponse.ok || cancelled) {
          return;
        }
        const latestProgress = (await progressResponse.json()) as JobProgress;
        setProgress(latestProgress);
        if (latestProgress.status === "running") {
          setActiveRequestId(latest.request_id);
          setIsGenerating(true);
        }
      } catch {
        // 历史记录是增强能力，读取失败不影响当前生成。
      }
    }

    loadHistory();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!isGenerating || !activeRequestId) {
      return;
    }

    let cancelled = false;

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
          setActiveView("comic");
        }
      } catch {
        // Partial result polling starts only after the backend has built the panel structure.
      }
    }

    pollProgress();
    pollResult();
    const timer = window.setInterval(() => {
      pollProgress();
      pollResult();
    }, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeRequestId, isGenerating]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = input.trim();
    if (!text || isGenerating) {
      return;
    }

    setError("");
    setIsGenerating(true);
    const requestId = crypto.randomUUID();
    historyOpenTokenRef.current += 1;
    setActiveRequestId(requestId);
    setSelectedRequestId(requestId);
    setOpeningHistoryRequestId("");
    setProgress(null);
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
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          request_id: requestId,
          novel_text: text,
          style
        })
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const result = (await response.json()) as GenerateResponse;
      upsertAssistantResult(result);
      setActiveView("comic");
    } catch {
      setError("后端服务未连接或生成失败");
      antdMessage.error("后端服务未连接或生成失败");
    } finally {
      setIsGenerating(false);
      setActiveRequestId("");
    }
  }

  const progressText =
    isGenerating && progress
      ? `${progress.stage_name} · ${progress.detail} · ${progress.elapsed_seconds}s`
      : isGenerating
        ? "正在连接后端进度..."
        : "";

  return (
    <main className="flex h-screen overflow-hidden bg-[#ecebe6] text-ink">
      <aside className="hidden w-[292px] shrink-0 border-r border-line bg-[#f7f7f4] p-4 md:flex md:flex-col">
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
          新建漫画
        </button>

        <nav className="space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.view;
            return (
              <button
                key={item.label}
                onClick={() => setActiveView(item.view)}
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

        <div className="mt-6 flex items-center justify-between px-2 text-xs font-medium uppercase tracking-[0.18em] text-[#8b867a]">
          <span>历史记录</span>
          <Clock3 size={14} />
        </div>
        <div className="mt-2 space-y-1">
          {resultHistory.length ? (
            resultHistory.map((item) => {
              const active = (selectedRequestId || selectedResult?.request_id) === item.request_id;
              return (
                <div
                  key={item.request_id}
                  className={`group relative flex w-full items-start gap-2 rounded-lg px-3 py-2 text-left ${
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
            })
          ) : (
            <div className="rounded-lg px-3 py-2 text-xs leading-5 text-[#7b766d]">
              暂无真实生成记录
            </div>
          )}
        </div>

        <div className="mt-auto space-y-1 border-t border-line pt-3">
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
              <span className="rounded-full border border-line bg-white px-2 py-0.5">810x1074</span>
              <span className="rounded-full border border-line bg-white px-2 py-0.5">安全检查未接入</span>
            </div>
          </div>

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
        </header>

        <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto px-4 py-5 md:px-8">
          <div className="mx-auto flex min-h-full max-w-6xl flex-col gap-5">
            <div className="flex-1">
              {activeView === "comic" ? (
                <ComicConversation
                  result={selectedResult}
                  isLoading={Boolean(openingHistoryRequestId && openingHistoryRequestId === selectedRequestId && !selectedResult)}
                />
              ) : (
                <NodeManagementView result={selectedResult} promptDraft={promptDraft} setPromptDraft={setPromptDraft} />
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
                    placeholder="粘贴小说正文，按 Enter 生成"
                    className="min-w-0 flex-1 border-0 bg-transparent px-1 text-sm outline-none placeholder:text-[#aaa59a]"
                  />
                  {progressText ? (
                    <span className="hidden max-w-[360px] truncate rounded-md bg-[#f2efe8] px-2 py-1 text-xs text-[#625f58] lg:inline" title={progressText}>
                      {progressText}
                    </span>
                  ) : error ? (
                    <span className="hidden text-sm text-[#b42318] sm:inline">{error}</span>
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

function ComicConversation({ result, isLoading }: { result: GenerateResponse | null; isLoading: boolean }) {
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
      <ComicResult result={result} />
    </div>
  );
}

function ComicResult({ result }: { result: GenerateResponse }) {
  return (
    <section className="rounded-xl border border-line bg-[#fbfaf7] p-5 shadow-soft">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm font-medium text-[#5b5750]">
          <BookOpen size={17} />
          连续漫画
        </div>
        <div className="flex gap-2 text-xs text-[#746f66]">
          <span className="rounded-full border border-line bg-white px-3 py-1">{result.panels.length} 分镜</span>
          <span className="rounded-full border border-line bg-white px-3 py-1">{result.pages.length} 页</span>
        </div>
      </div>
      <div className="mx-auto flex max-w-[430px] flex-col overflow-hidden rounded-lg border border-[#d8d3c8] bg-white">
        {result.panels.map((panel) => {
          const imageFailed = panel.image_status === "failed" || panel.image_status === "skipped";
          return (
            <figure key={panel.panel_id} className="relative border-b border-[#d8d3c8] last:border-b-0">
              <img src={mediaUrl(panel.image_url)} alt={panel.panel_id} className="comic-frame w-full object-cover" />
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

function NodeManagementView({
  result,
  promptDraft,
  setPromptDraft
}: {
  result: GenerateResponse | null;
  promptDraft: string;
  setPromptDraft: (value: string) => void;
}) {
  const llmStep = result?.pipeline.find((step) => step.key === "llm_pipeline");
  const imageStep = result?.pipeline.find((step) => step.key === "image_generation");
  const imageFailures = result?.panels.filter((panel) => panel.image_status === "failed") ?? [];
  const generatedReferences =
    (result?.characters.filter((asset) => asset.reference_status === "generated").length ?? 0) +
    (result?.locations.filter((asset) => asset.reference_status === "generated").length ?? 0);
  const imageGenerationDetail = imageStep?.detail ?? "已返回可视化占位图和图片 prompt";
  const imageGenerationValue = imageFailures.length
    ? `${imageGenerationDetail}；失败分镜：${imageFailures
        .map((panel) => `${panel.panel_id} ${truncate(panel.image_error || "未知错误", 42)}`)
        .join("；")}`
    : imageGenerationDetail;
  const resultRows = result
    ? [
        { label: "LLM结构化解析结果", value: llmStep?.detail ?? "已生成结构化节点" },
        { label: "小说清洗节点处理结果", value: truncate(result.cleaned_text, 120) },
        { label: "角色信息提取处理结果", value: result.characters.map((character) => character.name).join("、") || "暂无角色" },
        { label: "按需参考图生成结果", value: `${generatedReferences} 张参考图` },
        { label: "场景资产快照结果", value: `${result.scene_asset_snapshots.length} 个场景快照` },
        { label: "漫画场景分解结果", value: `${result.pages.length} 页 / ${result.panels.length} 个分镜` },
        { label: "分镜图片生成结果", value: imageGenerationValue }
      ]
    : [
        { label: "LLM结构化解析结果", value: "等待生成" },
        { label: "小说清洗节点处理结果", value: "等待生成" },
        { label: "角色信息提取处理结果", value: "等待生成" },
        { label: "按需参考图生成结果", value: "等待生成" },
        { label: "场景资产快照结果", value: "等待生成" },
        { label: "漫画场景分解结果", value: "等待生成" },
        { label: "分镜图片生成结果", value: "等待生成" }
      ];

  return (
    <section className="overflow-hidden rounded-xl border border-line bg-[#fbfaf7] shadow-soft">
      <div className="border-b border-line bg-white px-5 py-4">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <GitBranch size={17} />
          节点管理
        </div>
      </div>

      <div className="grid gap-0 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="border-b border-line lg:border-b-0 lg:border-r">
          <div className="bg-[#9fd4dd] px-5 py-3 text-sm font-semibold">小说清洗节点prompt</div>
          <div className="bg-[#d4f3f8] px-5 py-3 text-sm font-semibold">角色信息提取prompt</div>
          <div className="bg-[#ffd6d8] p-5">
            <textarea
              value={promptDraft}
              onChange={(event) => setPromptDraft(event.target.value)}
              className="min-h-[300px] w-full resize-none rounded-lg border border-[#e8b7bc] bg-white/55 p-4 text-sm leading-6 outline-none focus:border-[#2563eb]"
            />
            <div className="mt-4 rounded-lg bg-white/65 px-4 py-3 text-sm leading-6 text-[#34312e]">
              这里放所有 prompt，并支持在这里修改。后续接入持久化接口后，保存后的 prompt 会同步更新到后端对应节点。
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 border-t border-line bg-white p-5">
            <Metric label="角色资产" value={String(result?.characters.length ?? 0)} />
            <Metric label="地点资产" value={String(result?.locations.length ?? 0)} />
            <Metric label="场景快照" value={String(result?.scene_asset_snapshots.length ?? 0)} />
            <Metric label="分镜数量" value={String(result?.panels.length ?? 0)} />
          </div>
        </div>

        <div>
          <div className="bg-[#9fd4dd] px-5 py-3 text-sm font-semibold">小说清洗节点处理结果</div>
          <div className="bg-[#d4f3f8] px-5 py-3 text-sm font-semibold">角色信息提取处理结果</div>
          <div className="bg-[#8bd7e5] px-5 py-3 text-sm font-semibold">角色定妆图生成结果</div>
          <div className="bg-[#ffc6ca] p-5">
            <div className="space-y-3">
              {resultRows.map((row) => (
                <div key={row.label} className="rounded-lg bg-white/70 p-3">
                  <div className="mb-1 flex items-center gap-2 text-sm font-semibold">
                    <FileText size={15} />
                    {row.label}
                  </div>
                  <div className="text-sm leading-6 text-[#4a4540]">{row.value}</div>
                </div>
              ))}
            </div>
            <div className="mt-4 rounded-lg bg-white/65 px-4 py-3 text-sm leading-6 text-[#34312e]">
              这里放所有 AI 节点对应的生成结果，方便追溯效果原因。
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
