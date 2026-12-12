(() => {
  "use strict";

  const STORAGE_KEYS = {
    legacyChats: "offline_ai_chats_v1",
    migrated: "offline_ai_migrated_v2",
    activeId: "offline_ai_active_id_v2",
    settings: "offline_ai_settings_v2",
    theme: "offline_ai_theme_v1",
  };

  const DEFAULT_SETTINGS = {
    systemPrompt:
      "You are a helpful, accurate, and concise AI assistant running locally offline.",
    temperature: 0.7,
    maxTokens: 1024,
    voiceSpeed: 1.0,
    voiceId: "",
    sttLanguage: "en",
    useMemory: true,
    streamResponses: true,
    voiceAutoSend: false,
    autoSpeak: false,
  };

  const STARTER_PROMPTS = [
    {
      title: "Solve math step-by-step",
      desc: "Exact offline calculator + clean equations & formulas",
      prompt: "Solve the quadratic equation 2x^2 - 7x + 3 = 0 step by step and verify the roots.",
    },
    {
      title: "Write Python code",
      desc: "Build a fast SHA-256 duplicate file finder",
      prompt: "Write a clean Python function to recursively find duplicate files by SHA-256 hash.",
    },
    {
      title: "Analyze a PDF locally",
      desc: "Drop or attach any PDF and ask grounded questions",
      prompt: "Summarize the key points and main conclusions from my attached PDF document.",
    },
    {
      title: "Compare & structure",
      desc: "Create a structured offline trade-off table",
      prompt: "Create a concise markdown table comparing local vs cloud AI trade-offs for privacy.",
    },
  ];

  // DOM References
  const appShell = document.getElementById("app-shell");
  const sidebarBackdrop = document.getElementById("sidebar-backdrop");
  const openSidebarBtn = document.getElementById("open-sidebar-btn");
  const closeSidebarBtn = document.getElementById("close-sidebar-btn");

  const newChatBtn = document.getElementById("new-chat-btn");
  const headerNewChatBtn = document.getElementById("header-new-chat-btn");
  const docsManagerBtn = document.getElementById("docs-manager-btn");
  const docsCountBadge = document.getElementById("docs-count-badge");
  const clearChatBtn = document.getElementById("clear-chat-btn");
  const exportChatBtn = document.getElementById("export-chat-btn");
  const chatSearchInput = document.getElementById("chat-search-input");
  const historyList = document.getElementById("history-list");

  const chatTitleEl = document.getElementById("chat-title");
  const modelBadgeEl = document.getElementById("model-badge");

  const tabChatBtn = document.getElementById("tab-chat-btn");
  const tabDashboardBtn = document.getElementById("tab-dashboard-btn");
  const dashboardNavBtn = document.getElementById("dashboard-nav-btn");
  const chatView = document.getElementById("chat-view");
  const dashboardView = document.getElementById("dashboard-view");

  const dropZone = document.getElementById("drop-zone");
  const dropOverlay = document.getElementById("drop-overlay");
  const messagesViewport = document.getElementById("messages-viewport");
  const messagesContainer = document.getElementById("messages-container");

  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");

  const attachPdfBtn = document.getElementById("attach-pdf-btn");
  const pdfFileInput = document.getElementById("pdf-file-input");
  const attachmentsBar = document.getElementById("attachments-bar");
  const attachmentsList = document.getElementById("attachments-list");
  const useDocsCheckbox = document.getElementById("use-docs-checkbox");
  const quickSummarizeBtn = document.getElementById("quick-summarize-btn");
  const quickCompareBtn = document.getElementById("quick-compare-btn");

  const micBtn = document.getElementById("mic-btn");
  const autoSpeakBtn = document.getElementById("auto-speak-btn");
  const speakerIconOn = document.getElementById("speaker-icon-on");
  const speakerIconOff = document.getElementById("speaker-icon-off");
  const voiceBanner = document.getElementById("voice-banner");
  const voiceBannerText = document.getElementById("voice-banner-text");
  const voiceTimer = document.getElementById("voice-timer");
  const voiceCancelBtn = document.getElementById("voice-cancel-btn");

  const errorBanner = document.getElementById("error-banner");
  const errorBannerText = document.getElementById("error-banner-text");
  const retryBtn = document.getElementById("retry-btn");
  const dismissErrorBtn = document.getElementById("dismiss-error-btn");

  const engineStatusBtn = document.getElementById("engine-status-btn");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");

  const themeToggleBtn = document.getElementById("theme-toggle-btn");
  const themeIconSun = document.getElementById("theme-icon-sun");
  const themeIconMoon = document.getElementById("theme-icon-moon");
  const themeLabel = document.getElementById("theme-label");

  // Dashboard DOM
  const refreshMetricsBtn = document.getElementById("refresh-metrics-btn");
  const resetMetricsBtn = document.getElementById("reset-metrics-btn");
  const kpiAvgTps = document.getElementById("kpi-avg-tps");
  const kpiPeakTps = document.getElementById("kpi-peak-tps");
  const kpiAvgTtft = document.getElementById("kpi-avg-ttft");
  const kpiAvgTotal = document.getElementById("kpi-avg-total");
  const kpiCpu = document.getElementById("kpi-cpu");
  const kpiCores = document.getElementById("kpi-cores");
  const kpiRam = document.getElementById("kpi-ram");
  const kpiRamProc = document.getElementById("kpi-ram-proc");
  const chartTpsMeta = document.getElementById("chart-tps-meta");
  const tpsChartWrap = document.getElementById("tps-chart-wrap");
  const uptimeMeta = document.getElementById("uptime-meta");
  const engineStatusList = document.getElementById("engine-status-list");
  const runsCountMeta = document.getElementById("runs-count-meta");
  const runsTableBody = document.getElementById("runs-table-body");

  // Settings Modal
  const settingsBtn = document.getElementById("settings-btn");
  const settingsModal = document.getElementById("settings-modal");
  const closeSettingsBtn = document.getElementById("close-settings-btn");
  const systemPromptInput = document.getElementById("system-prompt-input");
  const temperatureInput = document.getElementById("temperature-input");
  const temperatureValue = document.getElementById("temperature-value");
  const maxTokensInput = document.getElementById("max-tokens-input");
  const voiceSpeedInput = document.getElementById("voice-speed-input");
  const voiceSpeedValue = document.getElementById("voice-speed-value");
  const voiceSelect = document.getElementById("voice-select");
  const sttLangSelect = document.getElementById("stt-lang-select");
  const streamToggleInput = document.getElementById("stream-toggle-input");
  const voiceAutosendInput = document.getElementById("voice-autosend-input");
  const memoryToggleInput = document.getElementById("memory-toggle-input");
  const memoryPreviewText = document.getElementById("memory-preview-text");
  const summarizeMemoryBtn = document.getElementById("summarize-memory-btn");
  const clearMemoryBtn = document.getElementById("clear-memory-btn");
  const saveSettingsBtn = document.getElementById("save-settings-btn");
  const resetSettingsBtn = document.getElementById("reset-settings-btn");
  const clearAllHistoryBtn = document.getElementById("clear-all-history-btn");

  // Document Manager & Summary Modal
  const docsModal = document.getElementById("docs-modal");
  const closeDocsModalBtn = document.getElementById("close-docs-modal-btn");
  const docsShowAllInput = document.getElementById("docs-show-all-input");
  const docsUploadMoreBtn = document.getElementById("docs-upload-more-btn");
  const docsManagerList = document.getElementById("docs-manager-list");
  const summaryModeSelect = document.getElementById("summary-mode-select");
  const summaryTopicInput = document.getElementById("summary-topic-input");
  const summaryPagesRow = document.getElementById("summary-pages-row");
  const summaryPageStart = document.getElementById("summary-page-start");
  const summaryPageEnd = document.getElementById("summary-page-end");
  const summaryStatusText = document.getElementById("summary-status-text");
  const runSummaryBtn = document.getElementById("run-summary-btn");

  // Rename Modal
  const renameModal = document.getElementById("rename-modal");
  const renameInput = document.getElementById("rename-input");
  const closeRenameBtn = document.getElementById("close-rename-btn");
  const cancelRenameBtn = document.getElementById("cancel-rename-btn");
  const saveRenameBtn = document.getElementById("save-rename-btn");

  // Confirm Modal
  const confirmModal = document.getElementById("confirm-modal");
  const confirmTitle = document.getElementById("confirm-title");
  const confirmMessage = document.getElementById("confirm-message");
  const closeConfirmBtn = document.getElementById("close-confirm-btn");
  const cancelConfirmBtn = document.getElementById("cancel-confirm-btn");
  const acceptConfirmBtn = document.getElementById("accept-confirm-btn");

  // State
  let conversations = [];
  let activeChat = null;
  let activeChatId = null;
  let searchQuery = "";
  let settings = { ...DEFAULT_SETTINGS };
  let activeView = "chat";
  let isGenerating = false;
  let activeAbortController = null;
  let confirmCallback = null;
  let renameTargetId = null;
  let lastFailedPrompt = null;
  let dashboardTimer = null;
  let selectedDocIds = new Set();
  let workspaceDocs = [];

  // Voice State
  let mediaRecorder = null;
  let recordedChunks = [];
  let recordingStream = null;
  let recordingTimerId = null;
  let recordingStartedAt = 0;
  let cancelRecordingFlag = false;
  let voiceBaseText = "";
  let liveTranscribeTimer = null;
  let liveTranscribeBusy = false;
  let liveTranscribePromise = null;
  let lastLiveChunkCount = 0;
  let activeAudio = null;
  let activeAudioUrl = null;
  let activeSpeakBtn = null;
  let ttsAbortController = null;
  let ttsUnlocked = false;
  let voiceStatus = { stt: { available: null }, tts: { available: null } };

  // Helpers
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatTime(isoString) {
    if (!isoString) return "";
    try {
      return new Date(isoString).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  }

  function formatRelativeDate(isoString) {
    if (!isoString) return "";
    const date = new Date(isoString);
    const now = new Date();
    const sameDay =
      date.getFullYear() === now.getFullYear() &&
      date.getMonth() === now.getMonth() &&
      date.getDate() === now.getDate();
    if (sameDay) {
      return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    return date.toLocaleDateString([], { month: "short", day: "numeric" });
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function formatUptime(sec) {
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${s}s`;
    return `${s}s`;
  }

  // Safe Offline LaTeX Math Renderer (Zero External Dependencies)
  const LATEX_SYMBOLS = {
    alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε",
    zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
    lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", varpi: "ϖ",
    rho: "ρ", sigma: "σ", varsigma: "ς", tau: "τ", upsilon: "υ",
    phi: "φ", varphi: "ϕ", chi: "χ", psi: "ψ", omega: "ω",
    Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ",
    Pi: "Π", Sigma: "Σ", Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
    times: "×", div: "÷", cdot: "·", pm: "±", mp: "∓", ast: "∗", star: "⋆",
    leq: "≤", le: "≤", geq: "≥", ge: "≥", neq: "≠", ne: "≠",
    approx: "≈", equiv: "≡", sim: "∼", simeq: "≃", cong: "≅", propto: "∝",
    ll: "≪", gg: "≫", infty: "∞", partial: "∂", nabla: "∇",
    sum: "∑", prod: "∏", coprod: "∐", int: "∫", iint: "∬", iiint: "∭", oint: "∮",
    forall: "∀", exists: "∃", nexists: "∄", in: "∈", notin: "∉", ni: "∋",
    subset: "⊂", subseteq: "⊆", supset: "⊃", supseteq: "⊇",
    cup: "∪", cap: "∩", emptyset: "∅", varnothing: "∅",
    land: "∧", lor: "∨", lnot: "¬", neg: "¬",
    to: "→", rightarrow: "→", leftarrow: "←", leftrightarrow: "↔",
    Rightarrow: "⇒", Leftarrow: "⇐", Leftrightarrow: "⇔", iff: "⇔", implies: "⇒", mapsto: "↦",
    therefore: "∴", because: "∵", angle: "∠", triangle: "△", perp: "⊥", parallel: "∥",
    circ: "°", degree: "°", ldots: "…", cdots: "⋯", vdots: "⋮", ddots: "⋱",
    langle: "⟨", rangle: "⟩", lceil: "⌈", rceil: "⌉", lfloor: "⌊", rfloor: "⌋",
    quad: " ", qquad: "  ",
  };

  function readLatexGroup(src, pos) {
    while (pos < src.length && (src[pos] === " " || src[pos] === "\t")) pos += 1;
    if (pos >= src.length) return { content: "", next: pos };
    if (src[pos] === "{") {
      let depth = 1;
      let i = pos + 1;
      while (i < src.length && depth > 0) {
        if (src[i] === "\\" && i + 1 < src.length) {
          i += 2;
          continue;
        }
        if (src[i] === "{") depth += 1;
        else if (src[i] === "}") depth -= 1;
        i += 1;
      }
      return { content: src.slice(pos + 1, Math.max(pos + 1, i - 1)), next: i };
    }
    if (src[pos] === "\\") {
      const m = src.slice(pos).match(/^\\([a-zA-Z]+|.)/);
      if (m) return { content: m[0], next: pos + m[0].length };
    }
    return { content: src[pos], next: pos + 1 };
  }

  function renderLatexEnv(envName, body) {
    const rows = body
      .split(/\\\\/)
      .map((r) => r.trim())
      .filter(Boolean);
    const renderedRows = rows
      .map((row) => {
        const cols = row.split("&").map((c) => `<td>${parseLatexFragment(c.trim())}</td>`);
        return `<tr>${cols.join("")}</tr>`;
      })
      .join("");
    const cls = envName === "cases" ? "math-cases" : "math-matrix";
    return `<span class="${cls}"><table><tbody>${renderedRows}</tbody></table></span>`;
  }

  function parseLatexFragment(raw) {
    let src = String(raw || "").trim();
    let out = "";
    let i = 0;

    while (i < src.length) {
      const ch = src[i];

      if (ch === "\\") {
        // Escaped punctuation / spacing
        if (i + 1 < src.length && ",;:! ".includes(src[i + 1])) {
          out += src[i + 1] === " " || src[i + 1] === ";" ? "&nbsp;" : "&#8201;";
          i += 2;
          continue;
        }
        if (i + 1 < src.length && "{}%$&_#".includes(src[i + 1])) {
          out += escapeHtml(src[i + 1]);
          i += 2;
          continue;
        }
        if (src.startsWith("\\\\", i)) {
          out += "<br>";
          i += 2;
          continue;
        }

        const cmdMatch = src.slice(i + 1).match(/^[a-zA-Z]+/);
        if (!cmdMatch) {
          out += escapeHtml(ch);
          i += 1;
          continue;
        }
        const cmd = cmdMatch[0];
        i += 1 + cmd.length;

        if (cmd === "left" || cmd === "right" || cmd === "big" || cmd === "Big") {
          while (i < src.length && src[i] === " ") i += 1;
          if (src[i] === ".") {
            i += 1;
          } else if (src.startsWith("\\{", i) || src.startsWith("\\}", i)) {
            out += escapeHtml(src[i + 1]);
            i += 2;
          }
          continue;
        }

        if (cmd === "begin") {
          const env = readLatexGroup(src, i);
          i = env.next;
          const endToken = `\\end{${env.content}}`;
          const endIdx = src.indexOf(endToken, i);
          if (endIdx !== -1) {
            const inner = src.slice(i, endIdx);
            out += renderLatexEnv(env.content, inner);
            i = endIdx + endToken.length;
            continue;
          }
        }

        if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
          const num = readLatexGroup(src, i);
          const den = readLatexGroup(src, num.next);
          i = den.next;
          out += `<span class="math-frac"><span class="math-num">${parseLatexFragment(num.content)}</span><span class="math-den">${parseLatexFragment(den.content)}</span></span>`;
          continue;
        }

        if (cmd === "sqrt") {
          let rootHtml = "";
          while (i < src.length && src[i] === " ") i += 1;
          if (src[i] === "[") {
            const closeIdx = src.indexOf("]", i + 1);
            if (closeIdx !== -1) {
              rootHtml = `<sup class="math-root-n">${parseLatexFragment(src.slice(i + 1, closeIdx))}</sup>`;
              i = closeIdx + 1;
            }
          }
          const rad = readLatexGroup(src, i);
          i = rad.next;
          out += `<span class="math-sqrt">${rootHtml}<span class="math-radic">√</span><span class="math-radicand">${parseLatexFragment(rad.content)}</span></span>`;
          continue;
        }

        if (cmd === "text" || cmd === "mathrm" || cmd === "operatorname") {
          const grp = readLatexGroup(src, i);
          i = grp.next;
          out += `<span class="math-text">${escapeHtml(grp.content)}</span>`;
          continue;
        }

        if (cmd === "mathbf" || cmd === "textbf" || cmd === "boldsymbol") {
          const grp = readLatexGroup(src, i);
          i = grp.next;
          out += `<strong>${parseLatexFragment(grp.content)}</strong>`;
          continue;
        }

        if (cmd === "overline" || cmd === "bar") {
          const grp = readLatexGroup(src, i);
          i = grp.next;
          out += `<span class="math-overline">${parseLatexFragment(grp.content)}</span>`;
          continue;
        }

        if (cmd === "hat" || cmd === "vec") {
          const grp = readLatexGroup(src, i);
          i = grp.next;
          const accent = cmd === "vec" ? "⃗" : "̂";
          out += `<span class="math-var">${parseLatexFragment(grp.content)}${accent}</span>`;
          continue;
        }

        if (LATEX_SYMBOLS[cmd]) {
          out += `<span class="math-sym">${LATEX_SYMBOLS[cmd]}</span>`;
          continue;
        }

        // Known upright math functions like \sin, \cos, \log, \lim
        if (/^(sin|cos|tan|csc|sec|cot|arcsin|arccos|arctan|sinh|cosh|tanh|log|ln|lg|exp|lim|max|min|sup|inf|det|gcd|lcm|mod)$/.test(cmd)) {
          out += `<span class="math-fn">${escapeHtml(cmd)}</span>`;
          continue;
        }

        out += escapeHtml(cmd);
        continue;
      }

      if (ch === "^" || ch === "_") {
        const tag = ch === "^" ? "sup" : "sub";
        const grp = readLatexGroup(src, i + 1);
        i = grp.next;
        const inner = grp.content === "\\circ" ? "°" : parseLatexFragment(grp.content);
        out += `<${tag}>${inner}</${tag}>`;
        continue;
      }

      if (ch === "{") {
        const grp = readLatexGroup(src, i);
        i = grp.next;
        out += parseLatexFragment(grp.content);
        continue;
      }

      if ("+-=<>/*(),[]|!".includes(ch)) {
        const mapped = ch === "-" ? "−" : escapeHtml(ch);
        if ("+-=<>".includes(ch)) {
          out += `<span class="math-op">${mapped}</span>`;
        } else {
          out += mapped;
        }
        i += 1;
        continue;
      }

      if (/[a-zA-Z]/.test(ch)) {
        out += `<var class="math-var">${ch}</var>`;
        i += 1;
        continue;
      }

      out += escapeHtml(ch);
      i += 1;
    }

    return out;
  }

  function renderMathBlockHtml(rawLatex) {
    const trimmed = String(rawLatex || "").trim();
    const html = parseLatexFragment(trimmed);
    return (
      `<div class="math-block" data-latex="${escapeHtml(trimmed)}">` +
        `<div class="math-block-body">${html}</div>` +
        `<button type="button" class="copy-math-btn" title="Copy LaTeX">TeX</button>` +
      `</div>`
    );
  }

  function looksLikeMath(inner) {
    const s = inner.trim();
    if (!s) return false;
    // Avoid mistaking currency pairs like "$50 and $60" for math
    if (/^\d+(?:[.,]\d+)?(?:\s+(?:and|to|or|for|per|each|in|of)\b|$)/i.test(s)) {
      return false;
    }
    return /[=+\-*/^_\\<>]|\\|[a-zA-Z]\s*\(/.test(s) || /^[a-zA-Z](?:\d|['′])?$/.test(s);
  }

  // Lightweight Offline Code Syntax Highlighter
  function highlightCode(rawCode, lang) {
    const escaped = escapeHtml(rawCode);
    const l = (lang || "").toLowerCase();
    const tokens = [];
    const stash = (cls, text) => {
      const idx = tokens.length;
      tokens.push(`<span class="tok-${cls}">${text}</span>`);
      return `\u0000TOK${idx}\u0000`;
    };

    let work = escaped;
    // Comments (# or // or /* ... */)
    work = work.replace(/(\/\*[\s\S]*?\*\/|\/\/[^\n]*|#[^\n]*)/g, (m) => stash("comment", m));
    // Strings ("...", '...', `...`)
    work = work.replace(/(&quot;(?:\\.|(?!&quot;)[^\\\n])*&quot;|&#39;(?:\\.|(?!&#39;)[^\\\n])*&#39;|`[^`\n]*`)/g, (m) =>
      stash("string", m)
    );
    // Keywords
    const kwRe =
      /\b(def|class|return|import|from|as|if|elif|else|for|while|break|continue|try|except|finally|with|yield|async|await|lambda|pass|raise|in|is|not|and|or|None|True|False|function|const|let|var|export|default|switch|case|new|throw|catch|typeof|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|JOIN|ORDER|BY|LIMIT)\b/g;
    if (l !== "text" && l !== "txt" && l !== "plaintext") {
      work = work.replace(kwRe, (m) => `<span class="tok-keyword">${m}</span>`);
      work = work.replace(/\b(\d+(?:\.\d+)?)\b/g, `<span class="tok-number">$1</span>`);
    }

    return work.replace(/\u0000TOK(\d+)\u0000/g, (_, idx) => tokens[Number(idx)]);
  }

  // Safe Offline Markdown Renderer (with tables, offline LaTeX math, + syntax highlighting)
  function formatInlineMarkdown(text) {
    let raw = String(text || "");
    const protectedTokens = [];
    const protect = (html) => {
      const idx = protectedTokens.length;
      protectedTokens.push(html);
      return `\u0000PROT${idx}\u0000`;
    };

    // 1. Protect inline code first
    raw = raw.replace(/`([^`\n]+)`/g, (_, code) =>
      protect(`<code class="inline-code">${escapeHtml(code)}</code>`)
    );

    // 2. Protect \( ... \) inline math
    raw = raw.replace(/\\\(([\s\S]*?)\\\)/g, (_, math) =>
      protect(`<span class="math-inline">${parseLatexFragment(math)}</span>`)
    );

    // 3. Protect $ ... $ inline math (with currency guard)
    raw = raw.replace(/(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (full, math) => {
      if (!looksLikeMath(math)) return full;
      return protect(`<span class="math-inline">${parseLatexFragment(math)}</span>`);
    });

    let escaped = escapeHtml(raw);
    escaped = escaped
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/__([^_\n]+)__/g, "<strong>$1</strong>")
      .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
      .replace(/(^|[^\w])_([^_\n]+)_([^\w]|$)/g, "$1<em>$2</em>$3");

    return escaped.replace(/\u0000PROT(\d+)\u0000/g, (_, i) => protectedTokens[Number(i)]);
  }

  function isTableRow(line) {
    return /^\|.*\|$/.test(line.trim());
  }

  function isTableDivider(line) {
    return /^\|[\s:-]+\|/.test(line.trim());
  }

  function parseTableCells(line) {
    return line
      .trim()
      .slice(1, -1)
      .split("|")
      .map((cell) => cell.trim());
  }

  function renderMarkdownBlocks(text) {
    const lines = text.replace(/\r\n/g, "\n").split("\n");
    const html = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i += 1;
        continue;
      }

      const headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
      if (headingMatch) {
        const level = Math.min(3, headingMatch[1].length);
        html.push(`<h${level}>${formatInlineMarkdown(headingMatch[2])}</h${level}>`);
        i += 1;
        continue;
      }

      if (/^---+$/.test(line.trim())) {
        html.push("<hr>");
        i += 1;
        continue;
      }

      if (isTableRow(line) && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
        const headers = parseTableCells(line);
        i += 2;
        const rows = [];
        while (i < lines.length && isTableRow(lines[i])) {
          rows.push(parseTableCells(lines[i]));
          i += 1;
        }
        const ths = headers.map((h) => `<th>${formatInlineMarkdown(h)}</th>`).join("");
        const trs = rows
          .map(
            (r) =>
              `<tr>${r.map((c) => `<td>${formatInlineMarkdown(c)}</td>`).join("")}</tr>`
          )
          .join("");
        html.push(`<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`);
        continue;
      }

      if (line.trim().startsWith(">")) {
        const quoteLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i += 1;
        }
        html.push(`<blockquote>${formatInlineMarkdown(quoteLines.join(" "))}</blockquote>`);
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(`<li>${formatInlineMarkdown(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`);
          i += 1;
        }
        html.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${formatInlineMarkdown(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
          i += 1;
        }
        html.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^---+$/.test(lines[i].trim()) &&
        !lines[i].trim().startsWith(">") &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !(isTableRow(lines[i]) && i + 1 < lines.length && isTableDivider(lines[i + 1]))
      ) {
        paraLines.push(formatInlineMarkdown(lines[i]));
        i += 1;
      }
      html.push(`<p>${paraLines.join("<br>")}</p>`);
    }

    return html.join("");
  }

  function renderMarkdown(markdownText, isStreaming = false) {
    let source = String(markdownText || "");
    const blockTokens = [];
    const stashBlock = (html) => {
      const idx = blockTokens.length;
      blockTokens.push(html);
      return `\n\n\u0000BLOCK${idx}\u0000\n\n`;
    };

    // 1. Extract fenced code blocks
    source = source.replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g, (_, rawLang, rawCode) => {
      const lang = escapeHtml(rawLang || "code");
      const cleanCode = rawCode.replace(/\n$/, "");
      const highlighted = highlightCode(cleanCode, rawLang);
      return stashBlock(
        `<div class="code-block">` +
          `<div class="code-block-header">` +
            `<span>${lang}</span>` +
            `<button type="button" class="copy-code-btn">Copy</button>` +
          `</div>` +
          `<pre><code>${highlighted}</code></pre>` +
        `</div>`
      );
    });

    // 2. Extract display math blocks: $$...$$ and \[...\]
    source = source.replace(/\$\$([\s\S]*?)\$\$/g, (_, math) => stashBlock(renderMathBlockHtml(math)));
    source = source.replace(/\\\[([\s\S]*?)\\\]/g, (_, math) => stashBlock(renderMathBlockHtml(math)));

    const rendered = renderMarkdownBlocks(source);
    let output = rendered.replace(/<p>\u0000BLOCK(\d+)\u0000<\/p>|\u0000BLOCK(\d+)\u0000/g, (_, a, b) => {
      const idx = Number(a !== undefined ? a : b);
      return blockTokens[idx] || "";
    });

    if (!output) {
      output = `<p>${escapeHtml(String(markdownText || ""))}</p>`;
    }
    if (isStreaming) {
      output += `<span class="stream-cursor" aria-hidden="true"></span>`;
    }
    return output;
  }

  // Settings & Theme Persistence
  function loadSettings() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEYS.settings) || "{}");
      if (saved && typeof saved === "object") {
        settings = {
          systemPrompt:
            typeof saved.systemPrompt === "string" && saved.systemPrompt.trim()
              ? saved.systemPrompt
              : DEFAULT_SETTINGS.systemPrompt,
          temperature:
            typeof saved.temperature === "number" ? saved.temperature : DEFAULT_SETTINGS.temperature,
          maxTokens:
            typeof saved.maxTokens === "number" ? saved.maxTokens : DEFAULT_SETTINGS.maxTokens,
          voiceSpeed:
            typeof saved.voiceSpeed === "number" ? saved.voiceSpeed : DEFAULT_SETTINGS.voiceSpeed,
          voiceId:
            typeof saved.voiceId === "string" ? saved.voiceId : DEFAULT_SETTINGS.voiceId,
          sttLanguage:
            typeof saved.sttLanguage === "string"
              ? saved.sttLanguage
              : DEFAULT_SETTINGS.sttLanguage,
          useMemory:
            typeof saved.useMemory === "boolean" ? saved.useMemory : DEFAULT_SETTINGS.useMemory,
          streamResponses:
            typeof saved.streamResponses === "boolean"
              ? saved.streamResponses
              : DEFAULT_SETTINGS.streamResponses,
          voiceAutoSend:
            typeof saved.voiceAutoSend === "boolean"
              ? saved.voiceAutoSend
              : DEFAULT_SETTINGS.voiceAutoSend,
          autoSpeak:
            typeof saved.autoSpeak === "boolean" ? saved.autoSpeak : DEFAULT_SETTINGS.autoSpeak,
        };
      }
    } catch {
      settings = { ...DEFAULT_SETTINGS };
    }

    const savedTheme = localStorage.getItem(STORAGE_KEYS.theme) || "dark";
    applyTheme(savedTheme);
    updateAutoSpeakButton();
  }

  function saveSettingsToStorage() {
    try {
      localStorage.setItem(STORAGE_KEYS.settings, JSON.stringify(settings));
    } catch {
      // Ignore storage quota errors
    }
  }

  function applyTheme(theme) {
    const normalized = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", normalized);
    localStorage.setItem(STORAGE_KEYS.theme, normalized);

    if (normalized === "light") {
      themeIconSun.classList.add("hidden");
      themeIconMoon.classList.remove("hidden");
      themeLabel.textContent = "Dark";
    } else {
      themeIconSun.classList.remove("hidden");
      themeIconMoon.classList.add("hidden");
      themeLabel.textContent = "Light";
    }
  }

  function updateAutoSpeakButton() {
    const enabled = Boolean(settings.autoSpeak);
    autoSpeakBtn.classList.toggle("active", enabled);
    autoSpeakBtn.setAttribute("aria-pressed", enabled ? "true" : "false");
    autoSpeakBtn.title = enabled
      ? "Auto-speak AI replies (ON) — click to turn off"
      : "Auto-speak AI replies (OFF) — click to turn on";
    if (speakerIconOn && speakerIconOff) {
      speakerIconOn.classList.toggle("hidden", !enabled);
      speakerIconOff.classList.toggle("hidden", enabled);
    }
  }

  function unlockAudioPlayback() {
    if (ttsUnlocked) return;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) {
        const ctx = new Ctx();
        if (ctx.state === "suspended") ctx.resume().catch(() => {});
        setTimeout(() => ctx.close().catch(() => {}), 200);
      }
      ttsUnlocked = true;
    } catch {
      // Ignore if AudioContext is unavailable
    }
  }

  // API Client
  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    let data = {};
    try {
      data = await resp.json();
    } catch {
      data = {};
    }
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  async function migrateLegacyLocalStorage() {
    if (localStorage.getItem(STORAGE_KEYS.migrated)) return;
    try {
      const raw = localStorage.getItem(STORAGE_KEYS.legacyChats);
      if (raw) {
        const legacy = JSON.parse(raw);
        if (Array.isArray(legacy) && legacy.length > 0) {
          await apiJson("/api/conversations/import", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ conversations: legacy }),
          });
        }
      }
    } catch {
      // Best-effort migration
    } finally {
      localStorage.setItem(STORAGE_KEYS.migrated, "1");
    }
  }

  async function refreshConversations(query = searchQuery) {
    const qs = query ? `?q=${encodeURIComponent(query)}` : "";
    const data = await apiJson(`/api/conversations${qs}`);
    conversations = data.conversations || [];
    renderHistory();
  }

  async function loadConversation(convId) {
    const data = await apiJson(`/api/conversations/${encodeURIComponent(convId)}`);
    activeChat = data.conversation;
    activeChatId = activeChat.id;
    localStorage.setItem(STORAGE_KEYS.activeId, activeChatId);
    renderHistory();
    renderAttachments();
    renderMessages();
    for (const doc of activeChat?.documents || []) {
      if (doc.status === "processing" && !activePollDocIds.has(doc.id)) {
        watchBackgroundDocument(doc.id, activeChat.id);
      }
    }
  }

  async function initializeWorkspace() {
    await Promise.allSettled([checkHealth(), migrateLegacyLocalStorage()]);
    await refreshConversations("");

    if (conversations.length === 0) {
      const created = await apiJson("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New Chat" }),
      });
      conversations = [created.conversation];
    }

    const savedId = localStorage.getItem(STORAGE_KEYS.activeId);
    const targetId =
      savedId && conversations.some((c) => c.id === savedId)
        ? savedId
        : conversations[0].id;

    await loadConversation(targetId);
  }

  // View Switching & Sidebar
  function isMobileViewport() {
    return window.innerWidth <= 820;
  }

  function openSidebar() {
    if (isMobileViewport()) {
      appShell.classList.add("mobile-sidebar-open");
    } else {
      appShell.classList.remove("sidebar-collapsed");
    }
  }

  function closeSidebar() {
    if (isMobileViewport()) {
      appShell.classList.remove("mobile-sidebar-open");
    } else {
      appShell.classList.add("sidebar-collapsed");
    }
  }

  function switchView(view) {
    activeView = view === "dashboard" ? "dashboard" : "chat";
    chatView.classList.toggle("hidden", activeView !== "chat");
    dashboardView.classList.toggle("hidden", activeView !== "dashboard");
    tabChatBtn.classList.toggle("active", activeView === "chat");
    tabDashboardBtn.classList.toggle("active", activeView === "dashboard");
    dashboardNavBtn.classList.toggle("active", activeView === "dashboard");

    if (activeView === "dashboard") {
      loadDashboardMetrics();
      if (!dashboardTimer) {
        dashboardTimer = setInterval(() => {
          if (activeView === "dashboard") loadDashboardMetrics();
        }, 5000);
      }
    } else if (dashboardTimer) {
      clearInterval(dashboardTimer);
      dashboardTimer = null;
    }

    if (isMobileViewport()) closeSidebar();
  }

  // Error Banner
  function showError(message, canRetry = false) {
    errorBannerText.textContent = message;
    retryBtn.classList.toggle("hidden", !canRetry);
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
    lastFailedPrompt = null;
  }

  // Rendering: History
  function renderHistory() {
    historyList.innerHTML = "";
    if (!conversations.length) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = searchQuery ? "No matching chats." : "No conversations yet.";
      historyList.appendChild(empty);
      return;
    }

    for (const chat of conversations) {
      const item = document.createElement("div");
      item.className = `history-item${chat.id === activeChatId ? " active" : ""}`;
      item.setAttribute("role", "button");
      item.setAttribute("tabindex", "0");

      const msgCount = chat.message_count || 0;
      const docCount = chat.document_count || 0;
      const docTag = docCount > 0 ? ` · ${docCount} PDF` : "";
      const metaText = `${msgCount} ${msgCount === 1 ? "msg" : "msgs"}${docTag} · ${formatRelativeDate(
        chat.updatedAt
      )}`;

      const pinBadge = chat.pinned
        ? `<span class="history-pin-badge" title="Pinned">
             <svg viewBox="0 0 24 24" width="11" height="11" fill="currentColor"><path d="M16 3l5 5-4 4v5l-2 2-4-4-5 5H4v-2l5-5-4-4 2-2h5l4-4z"/></svg>
           </span>`
        : "";

      item.innerHTML = `
        <span class="history-item-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
        </span>
        <div class="history-item-body">
          <div class="history-item-title-row">
            ${pinBadge}
            <span class="history-item-title">${escapeHtml(chat.title || "New Chat")}</span>
          </div>
          <span class="history-item-meta">${escapeHtml(metaText)}</span>
        </div>
        <div class="history-item-actions">
          <button class="history-action-btn${chat.pinned ? " pinned" : ""}" data-action="pin" type="button" title="${chat.pinned ? "Unpin" : "Pin"} chat" aria-label="Pin chat">
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>
          </button>
          <button class="history-action-btn" data-action="rename" type="button" title="Rename chat" aria-label="Rename chat">
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
          </button>
          <button class="history-action-btn danger" data-action="delete" type="button" title="Delete chat" aria-label="Delete chat">
            <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
          </button>
        </div>
      `;

      item.addEventListener("click", (e) => {
        const actionBtn = e.target.closest("[data-action]");
        if (actionBtn) {
          e.stopPropagation();
          const action = actionBtn.getAttribute("data-action");
          if (action === "delete") deleteChat(chat.id);
          if (action === "rename") openRenameModal(chat);
          if (action === "pin") togglePinChat(chat);
          return;
        }
        selectChat(chat.id);
      });

      item.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectChat(chat.id);
        }
      });

      historyList.appendChild(item);
    }
  }

  function getSelectedDocumentIds() {
    const docs = activeChat?.documents || [];
    if (!docs.length && selectedDocIds.size === 0) return [];
    const activeIds = new Set(docs.map((d) => d.id));
    const chosen = [...selectedDocIds].filter((id) => activeIds.has(id) || workspaceDocs.some((w) => w.id === id));
    return chosen;
  }

  // Rendering: Attachments
  function renderAttachments() {
    const docs = activeChat?.documents || [];
    attachmentsList.innerHTML = "";
    attachmentsBar.classList.toggle("hidden", docs.length === 0);

    if (docsCountBadge) {
      docsCountBadge.textContent = String(docs.length);
      docsCountBadge.classList.toggle("hidden", docs.length === 0);
    }

    // Default-select ready documents and unselect failed ones
    docs.forEach((d) => {
      if (d.status === "error") {
        selectedDocIds.delete(d.id);
      } else if (!selectedDocIds.has(d.id) && !d._userDeselected) {
        selectedDocIds.add(d.id);
      }
    });

    for (const doc of docs) {
      const chip = document.createElement("div");
      chip.className = "attachment-chip";
      if (doc.status === "error" && doc.error) {
        chip.title = doc.error;
      }
      const isSelected = doc.status !== "error" && selectedDocIds.has(doc.id);
      const errTitle = escapeHtml(doc.error || "Document indexing failed");
      const methodBadge =
        doc.status === "processing"
          ? '<span class="doc-badge processing">Indexing...</span>'
          : doc.status === "error"
            ? `<span class="doc-badge err" title="${errTitle}">Failed</span>`
            : doc.ocr_pages > 0
              ? `<span class="doc-badge ocr">${doc.extraction_method === "hybrid" ? "Hybrid OCR" : "OCR"}</span>`
              : "";
      chip.innerHTML = `
        <input type="checkbox" class="doc-chip-check" ${isSelected ? "checked" : ""} ${doc.status === "error" ? "disabled" : ""} title="${doc.status === "error" ? errTitle : "Include in Q&amp;A and comparison"}">
        <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
        <span>${escapeHtml(doc.filename)}</span>
        ${methodBadge}
        <span class="attachment-chip-meta">${doc.page_count}p · ${doc.chunk_count} chunks</span>
        <button class="attachment-remove" type="button" title="Remove document from chat" aria-label="Remove document">&times;</button>
      `;
      const cb = chip.querySelector(".doc-chip-check");
      cb.addEventListener("change", () => {
        if (cb.checked) {
          doc._userDeselected = false;
          selectedDocIds.add(doc.id);
        } else {
          doc._userDeselected = true;
          selectedDocIds.delete(doc.id);
        }
        if (quickCompareBtn) {
          quickCompareBtn.classList.toggle("hidden", getSelectedDocumentIds().length < 2);
        }
      });
      chip.querySelector(".attachment-remove").addEventListener("click", () => deleteDocument(doc.id));
      attachmentsList.appendChild(chip);
    }

    if (quickCompareBtn) {
      quickCompareBtn.classList.toggle("hidden", getSelectedDocumentIds().length < 2);
    }
  }

  // Rendering: Welcome & Messages
  function renderWelcome() {
    const wrapper = document.createElement("div");
    wrapper.className = "welcome-screen";
    wrapper.innerHTML = `
      <div class="welcome-logo" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="3" width="7" height="7" rx="1.5"/>
          <rect x="14" y="3" width="7" height="7" rx="1.5"/>
          <rect x="3" y="14" width="7" height="7" rx="1.5"/>
          <path d="M17.5 14v7M14 17.5h7"/>
        </svg>
      </div>
      <h2>offGrid — Your AI. Your Machine. Your Rules.</h2>
      <p>Privacy-focused local AI assistant powered by OpenSet-LLM, SQLite history, offline PDF Q&amp;A, Whisper STT, and Piper TTS.</p>
      <div class="capability-pills">
        <span class="capability-pill">Live SSE Streaming</span>
        <span class="capability-pill">Tesseract OCR + Hybrid RAG</span>
        <span class="capability-pill">FAISS Vector Search</span>
        <span class="capability-pill">Map-Reduce Summaries</span>
        <span class="capability-pill">Offline Voice &amp; Memory</span>
      </div>
      <div class="starter-grid"></div>
    `;

    const grid = wrapper.querySelector(".starter-grid");
    for (const starter of STARTER_PROMPTS) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "starter-card";
      card.innerHTML = `
        <span class="starter-card-title">${escapeHtml(starter.title)}</span>
        <span class="starter-card-desc">${escapeHtml(starter.desc)}</span>
      `;
      card.addEventListener("click", () => {
        if (isGenerating) return;
        messageInput.value = starter.prompt;
        resizeComposer();
        updateSendButtonState();
        sendMessage();
      });
      grid.appendChild(card);
    }

    messagesContainer.appendChild(wrapper);
  }

  function createSourcesBlock(sources) {
    const wrap = document.createElement("div");
    const chips = document.createElement("div");
    chips.className = "message-sources";
    const preview = document.createElement("div");
    preview.className = "source-excerpt-box hidden";

    sources.forEach((src, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "source-chip";
      chip.textContent = `[Source ${idx + 1}] ${src.filename} · p.${src.page_number}`;
      chip.addEventListener("click", () => {
        const isSame = preview.dataset.idx === String(idx) && !preview.classList.contains("hidden");
        if (isSame) {
          preview.classList.add("hidden");
          return;
        }
        preview.dataset.idx = String(idx);
        preview.textContent = `${src.filename} (Page ${src.page_number}, score ${src.score}): ${src.excerpt}`;
        preview.classList.remove("hidden");
      });
      chips.appendChild(chip);
    });

    wrap.appendChild(chips);
    wrap.appendChild(preview);
    return wrap;
  }

  function createCalculationsBlock(calculations) {
    const wrap = document.createElement("div");
    wrap.className = "calc-verified-row";
    calculations.forEach((calc) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "calc-verified-chip";
      chip.title = "Exact value verified offline via Python AST calculator (click to copy)";
      chip.innerHTML = `<span class="calc-check">✓</span><span>${escapeHtml(calc.expression)} = <strong>${escapeHtml(calc.result)}</strong></span>`;
      chip.addEventListener("click", () => {
        navigator.clipboard?.writeText(String(calc.result)).catch(() => {});
        chip.classList.add("copied");
        setTimeout(() => chip.classList.remove("copied"), 1000);
      });
      wrap.appendChild(chip);
    });
    return wrap;
  }

  function createMessageRow(msg, isLastAssistant = false) {
    const row = document.createElement("div");
    row.className = `message-row ${msg.role}`;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = msg.role === "user" ? "You" : "AI";

    const bubbleWrap = document.createElement("div");
    bubbleWrap.className = "bubble-wrap";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (msg.role === "user") {
      bubble.textContent = msg.content;
    } else {
      bubble.innerHTML = renderMarkdown(msg.content, Boolean(msg.streaming));
    }

    bubbleWrap.appendChild(bubble);

    const calcs =
      Array.isArray(msg.calculations) && msg.calculations.length > 0
        ? msg.calculations
        : msg.metrics && Array.isArray(msg.metrics.calculations) && msg.metrics.calculations.length > 0
          ? msg.metrics.calculations
          : [];
    if (msg.role === "assistant" && calcs.length > 0) {
      bubbleWrap.appendChild(createCalculationsBlock(calcs));
    }

    if (msg.role === "assistant" && Array.isArray(msg.sources) && msg.sources.length > 0) {
      bubbleWrap.appendChild(createSourcesBlock(msg.sources));
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const timeSpan = document.createElement("span");
    timeSpan.textContent = formatTime(msg.timestamp);
    meta.appendChild(timeSpan);

    if (msg.role === "assistant" && msg.metrics) {
      const m = msg.metrics;
      if (m.tokens_per_sec) {
        const pill = document.createElement("span");
        pill.className = "meta-metric-pill";
        pill.textContent = `${m.tokens_per_sec} tok/s · TTFT ${Math.round(m.ttft_ms || 0)}ms`;
        meta.appendChild(pill);
      }
    }

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-action-btn";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", () => copyText(msg.content, copyBtn));
    meta.appendChild(copyBtn);

    if (msg.role === "user" && !isGenerating) {
      const reuseBtn = document.createElement("button");
      reuseBtn.type = "button";
      reuseBtn.className = "msg-action-btn";
      reuseBtn.textContent = "Edit";
      reuseBtn.title = "Load prompt into composer";
      reuseBtn.addEventListener("click", () => {
        messageInput.value = msg.content;
        resizeComposer();
        updateSendButtonState();
        messageInput.focus();
      });
      meta.appendChild(reuseBtn);
    }

    if (msg.role === "assistant" && !msg.streaming) {
      const speakBtn = document.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "msg-action-btn speak-action-btn";
      speakBtn.dataset.msgContent = msg.content;
      setSpeakBtnLabel(speakBtn, "Speak");
      const ttsUnavailable = voiceStatus.tts?.available === false;
      speakBtn.disabled = ttsUnavailable;
      speakBtn.title = ttsUnavailable
        ? "Local TTS model unavailable"
        : "Read aloud with local Piper TTS";
      speakBtn.addEventListener("click", () => {
        unlockAudioPlayback();
        toggleSpeakMessage(msg.content, speakBtn);
      });
      meta.appendChild(speakBtn);

      if (isLastAssistant) {
        const regenBtn = document.createElement("button");
        regenBtn.type = "button";
        regenBtn.className = "msg-action-btn";
        regenBtn.textContent = "Regenerate";
        regenBtn.addEventListener("click", regenerateLastReply);
        meta.appendChild(regenBtn);
      }
    }

    bubbleWrap.appendChild(meta);
    row.appendChild(avatar);
    row.appendChild(bubbleWrap);
    return row;
  }

  function createLoadingRow() {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    row.id = "loading-row";
    row.innerHTML = `
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="bubble-wrap">
        <div class="bubble loading-bubble">
          <div class="typing-dots" aria-hidden="true">
            <span></span><span></span><span></span>
          </div>
          <span class="loading-label">Thinking locally...</span>
        </div>
      </div>
    `;
    return row;
  }

  function renderMessages() {
    messagesContainer.innerHTML = "";
    if (!activeChat) return;

    chatTitleEl.textContent = activeChat.title || "New Chat";
    const msgs = activeChat.messages || [];
    clearChatBtn.disabled = msgs.length === 0 || isGenerating;
    exportChatBtn.disabled = msgs.length === 0;

    if (msgs.length === 0 && !isGenerating) {
      renderWelcome();
    } else {
      let lastAssistantIdx = -1;
      for (let i = msgs.length - 1; i >= 0; i--) {
        if (msgs[i].role === "assistant") {
          lastAssistantIdx = i;
          break;
        }
      }
      msgs.forEach((msg, idx) => {
        messagesContainer.appendChild(createMessageRow(msg, idx === lastAssistantIdx));
      });
    }

    scrollToBottom();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      messagesViewport.scrollTop = messagesViewport.scrollHeight;
    });
  }

  async function copyText(text, btnEl) {
    try {
      await navigator.clipboard.writeText(text);
      const original = btnEl.textContent;
      btnEl.textContent = "Copied";
      setTimeout(() => {
        btnEl.textContent = original;
      }, 1500);
    } catch {
      btnEl.textContent = "Failed";
    }
  }

  // Chat Actions
  async function createNewChat() {
    if (isGenerating) stopGeneration();
    stopActivePlayback();
    hideError();
    switchView("chat");

    if (activeChat && activeChat.messages.length === 0 && (!activeChat.documents || activeChat.documents.length === 0)) {
      messageInput.focus();
      if (isMobileViewport()) closeSidebar();
      return;
    }

    const created = await apiJson("/api/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "New Chat" }),
    });
    await refreshConversations();
    await loadConversation(created.conversation.id);
    messageInput.focus();
    if (isMobileViewport()) closeSidebar();
  }

  async function selectChat(chatId) {
    switchView("chat");
    if (chatId === activeChatId) {
      if (isMobileViewport()) closeSidebar();
      return;
    }
    if (isGenerating) stopGeneration();
    stopActivePlayback();
    hideError();
    await loadConversation(chatId);
    if (isMobileViewport()) closeSidebar();
  }

  async function togglePinChat(chat) {
    await apiJson(`/api/conversations/${encodeURIComponent(chat.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pinned: !chat.pinned }),
    });
    await refreshConversations();
  }

  async function deleteChat(chatId) {
    if (isGenerating && chatId === activeChatId) stopGeneration();
    await apiJson(`/api/conversations/${encodeURIComponent(chatId)}`, { method: "DELETE" });
    await refreshConversations();
    if (conversations.length === 0) {
      const created = await apiJson("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New Chat" }),
      });
      await refreshConversations();
      await loadConversation(created.conversation.id);
    } else if (activeChatId === chatId) {
      await loadConversation(conversations[0].id);
    }
  }

  function clearCurrentChat() {
    if (!activeChat || activeChat.messages.length === 0 || isGenerating) return;
    openConfirmModal(
      "Clear current chat?",
      "This removes all messages from this conversation while keeping attached PDFs.",
      async () => {
        const data = await apiJson(`/api/conversations/${encodeURIComponent(activeChat.id)}/clear`, {
          method: "POST",
        });
        activeChat = data.conversation;
        hideError();
        await refreshConversations();
        renderMessages();
        messageInput.focus();
      }
    );
  }

  async function clearAllChats() {
    if (isGenerating) stopGeneration();
    await apiJson("/api/conversations", { method: "DELETE" });
    const created = await apiJson("/api/conversations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "New Chat" }),
    });
    hideError();
    await refreshConversations();
    await loadConversation(created.conversation.id);
  }

  function exportActiveChat() {
    if (!activeChat) return;
    window.location.href = `/api/conversations/${encodeURIComponent(activeChat.id)}/export?format=pdf`;
  }

  // Streaming & Completion
  function setGenerating(generating) {
    isGenerating = generating;
    sendBtn.classList.toggle("hidden", generating);
    stopBtn.classList.toggle("hidden", !generating);
    clearChatBtn.disabled = generating || !(activeChat?.messages.length);
    updateSendButtonState();
  }

  function stopGeneration() {
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    setGenerating(false);
    if (activeChatId) {
      loadConversation(activeChatId).catch(() => {});
    }
  }

  async function sendMessage(overrideText = null, isRetry = false) {
    const text = (overrideText !== null ? overrideText : messageInput.value).trim();
    if (!text || isGenerating || !activeChat) return;

    unlockAudioPlayback();
    hideError();
    if (!isRetry) {
      messageInput.value = "";
      resizeComposer();
      activeChat.messages.push({
        role: "user",
        content: text,
        timestamp: new Date().toISOString(),
      });
    }

    setGenerating(true);

    if (settings.streamResponses) {
      await streamCompletion(text, isRetry);
    } else {
      await nonStreamCompletion(text, isRetry);
    }
  }

  async function streamCompletion(userText, isRetry) {
    const controller = new AbortController();
    activeAbortController = controller;

    // Render user message + streaming assistant placeholder bubble
    const streamingMsg = {
      role: "assistant",
      content: "",
      sources: [],
      metrics: null,
      streaming: true,
      timestamp: new Date().toISOString(),
    };
    activeChat.messages.push(streamingMsg);
    renderMessages();

    // Locate the streaming bubble DOM node for smooth incremental updates
    const rows = messagesContainer.querySelectorAll(".message-row.assistant");
    const lastRow = rows[rows.length - 1];
    const bubbleEl = lastRow ? lastRow.querySelector(".bubble") : null;
    if (bubbleEl) {
      bubbleEl.innerHTML = `
        <div class="loading-bubble" style="padding:0">
          <div class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></div>
          <span class="loading-label">Generating locally...</span>
        </div>`;
    }

    let renderTimer = null;
    let lastRenderAt = 0;
    const flushBubbleUpdate = () => {
      renderTimer = null;
      if (!bubbleEl) return;
      lastRenderAt = performance.now();
      bubbleEl.innerHTML = renderMarkdown(streamingMsg.content, true);
      messagesViewport.scrollTop = messagesViewport.scrollHeight;
    };
    const scheduleBubbleUpdate = () => {
      if (!bubbleEl) return;
      const elapsed = performance.now() - lastRenderAt;
      if (elapsed >= 45) {
        if (renderTimer) {
          clearTimeout(renderTimer);
          renderTimer = null;
        }
        requestAnimationFrame(flushBubbleUpdate);
      } else if (!renderTimer) {
        renderTimer = setTimeout(() => requestAnimationFrame(flushBubbleUpdate), 45 - elapsed);
      }
    };

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id: activeChat.id,
          persist: true,
          retry: isRetry,
          message: userText,
          messages: activeChat.messages
            .filter((m) => !m.streaming)
            .map((m) => ({ role: m.role, content: m.content })),
          system_prompt: settings.systemPrompt,
          temperature: settings.temperature,
          max_tokens: settings.maxTokens,
          use_documents: useDocsCheckbox.checked,
          selected_document_ids: getSelectedDocumentIds(),
          use_memory: settings.useMemory,
          use_calculator: true,
        }),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        let errJson = {};
        try { errJson = await response.json(); } catch {}
        throw new Error(errJson.error || `Server error (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamError = null;
      let donePayload = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventType = "message";
          const dataLines = [];
          for (const ln of lines) {
            if (ln.startsWith("event:")) {
              eventType = ln.slice(6).trim();
            } else if (ln.startsWith("data:")) {
              dataLines.push(ln.slice(5).trim());
            }
          }
          if (!dataLines.length) continue;
          let parsed = {};
          try {
            parsed = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          if (eventType === "meta") {
            streamingMsg.sources = parsed.sources || [];
            streamingMsg.calculations = parsed.calculations || [];
          } else if (eventType === "delta") {
            streamingMsg.content += parsed.content || "";
            scheduleBubbleUpdate();
          } else if (eventType === "done") {
            donePayload = parsed;
          } else if (eventType === "error") {
            streamError = parsed.error || "Streaming error";
          }
        }
      }

      if (renderTimer) {
        clearTimeout(renderTimer);
        renderTimer = null;
      }

      if (streamError) {
        throw new Error(streamError);
      }

      if (donePayload) {
        streamingMsg.content = donePayload.reply || streamingMsg.content;
        streamingMsg.sources = donePayload.sources || streamingMsg.sources;
        streamingMsg.calculations = donePayload.calculations || streamingMsg.calculations;
        streamingMsg.metrics = donePayload.metrics || null;
      }
      streamingMsg.streaming = false;

      await refreshConversations();
      await loadConversation(activeChat.id);
      checkHealth();

      if (settings.autoSpeak && streamingMsg.content && voiceStatus.tts?.available !== false) {
        const lastSpeakBtn = messagesContainer.querySelector(
          ".message-row.assistant:last-child .speak-action-btn"
        );
        if (lastSpeakBtn) toggleSpeakMessage(streamingMsg.content, lastSpeakBtn);
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      activeChat.messages = activeChat.messages.filter((m) => !m.streaming);
      lastFailedPrompt = userText;
      showError(
        err instanceof Error ? err.message : "Unable to reach Flask or OpenSet LLM.",
        true
      );
      renderMessages();
      checkHealth();
    } finally {
      activeAbortController = null;
      setGenerating(false);
    }
  }

  async function nonStreamCompletion(userText, isRetry) {
    const controller = new AbortController();
    activeAbortController = controller;
    renderMessages();
    messagesContainer.appendChild(createLoadingRow());
    scrollToBottom();

    try {
      await apiJson("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id: activeChat.id,
          persist: true,
          retry: isRetry,
          message: userText,
          messages: activeChat.messages.map((m) => ({ role: m.role, content: m.content })),
          system_prompt: settings.systemPrompt,
          temperature: settings.temperature,
          max_tokens: settings.maxTokens,
          use_documents: useDocsCheckbox.checked,
          selected_document_ids: getSelectedDocumentIds(),
          use_memory: settings.useMemory,
          use_calculator: true,
        }),
        signal: controller.signal,
      });

      await refreshConversations();
      await loadConversation(activeChat.id);
      checkHealth();

      if (settings.autoSpeak && voiceStatus.tts?.available !== false) {
        const lastMsg = [...(activeChat?.messages || [])]
          .reverse()
          .find((m) => m.role === "assistant" && m.content);
        const lastSpeakBtn = messagesContainer.querySelector(
          ".message-row.assistant:last-child .speak-action-btn"
        );
        if (lastMsg && lastSpeakBtn) {
          toggleSpeakMessage(lastMsg.content, lastSpeakBtn);
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      lastFailedPrompt = userText;
      showError(err instanceof Error ? err.message : "Completion failed.", true);
      renderMessages();
    } finally {
      activeAbortController = null;
      setGenerating(false);
    }
  }

  async function retryLastMessage() {
    if (isGenerating || !activeChat) return;
    const text =
      lastFailedPrompt ||
      [...activeChat.messages].reverse().find((m) => m.role === "user")?.content;
    if (!text) return;
    hideError();
    await sendMessage(text, true);
  }

  async function regenerateLastReply() {
    if (isGenerating || !activeChat) return;
    const lastUser = [...activeChat.messages].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    await sendMessage(lastUser.content, true);
  }

  // PDF & Scanned Image Upload, Polling, & Document QA
  const SUPPORTED_DOC_EXTS = [".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"];
  const activePollDocIds = new Set();

  async function pollDocumentUntilReady(docId) {
    if (activePollDocIds.has(docId)) return null;
    activePollDocIds.add(docId);
    try {
      let consecutiveNetErrors = 0;
      for (let i = 0; i < 180; i++) {
        await new Promise((r) => setTimeout(r, 650));
        let res;
        try {
          res = await apiJson(`/api/documents/${encodeURIComponent(docId)}/status`);
          consecutiveNetErrors = 0;
        } catch (netErr) {
          const msg = netErr instanceof Error ? netErr.message : "";
          if (msg.includes("Document not found")) {
            return null;
          }
          consecutiveNetErrors += 1;
          if (consecutiveNetErrors >= 5) throw netErr;
          continue;
        }

        const doc = res.document;
        if (!doc) return null;
        if (doc.status === "ready") return doc;
        if (doc.status === "error") {
          throw new Error(doc.error || "Document indexing failed.");
        }
      }
      throw new Error("Timed out waiting for background OCR/indexing.");
    } finally {
      activePollDocIds.delete(docId);
    }
  }

  function watchBackgroundDocument(docId, convId) {
    pollDocumentUntilReady(docId)
      .then(async (doc) => {
        if (doc && doc.ocr_warning) {
          showError(doc.ocr_warning);
        }
        if (activeChat && activeChat.id === convId) {
          await loadConversation(convId);
        }
        await refreshConversations();
        if (docsModal && !docsModal.classList.contains("hidden")) {
          await refreshDocsManager();
        }
      })
      .catch(async (err) => {
        selectedDocIds.delete(docId);
        showError(err instanceof Error ? err.message : "Document indexing failed.");
        if (activeChat && activeChat.id === convId) {
          await loadConversation(convId).catch(() => {});
        }
        await refreshConversations().catch(() => {});
        if (docsModal && !docsModal.classList.contains("hidden")) {
          await refreshDocsManager().catch(() => {});
        }
      });
  }

  async function uploadPdfFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || !activeChat) return;
    hideError();

    const targetChatId = activeChat.id;
    let uploadedAny = false;

    for (const file of files) {
      const lower = file.name.toLowerCase();
      if (!SUPPORTED_DOC_EXTS.some((ext) => lower.endsWith(ext))) {
        showError(`"${file.name}" is not a supported PDF or image file.`);
        continue;
      }
      const form = new FormData();
      form.append("file", file);
      form.append("conversation_id", targetChatId);
      // Always index asynchronously in background so UI never freezes and subsequent uploads work immediately
      form.append("async", "true");

      try {
        attachPdfBtn.disabled = true;
        const resp = await fetch("/api/documents/upload", { method: "POST", body: form });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          throw new Error(data.error || `Upload failed (${resp.status})`);
        }
        if (data.document?.id) {
          uploadedAny = true;
          selectedDocIds.add(data.document.id);
          if (data.document.ocr_warning) {
            showError(data.document.ocr_warning);
          }
          if (resp.status === 202 || data.document.status === "processing") {
            watchBackgroundDocument(data.document.id, targetChatId);
          }
        }
      } catch (err) {
        showError(err instanceof Error ? err.message : `Failed to upload ${file.name}`);
      } finally {
        attachPdfBtn.disabled = false;
      }
    }

    if (uploadedAny && activeChat && activeChat.id === targetChatId) {
      await loadConversation(targetChatId);
      await refreshConversations();
      if (docsModal && !docsModal.classList.contains("hidden")) {
        await refreshDocsManager();
      }
    }
  }

  async function deleteDocument(docId) {
    selectedDocIds.delete(docId);
    activePollDocIds.delete(docId);
    try {
      await apiJson(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (!msg.includes("Document not found")) {
        showError(msg || "Failed to remove document.");
      }
    }
    if (activeChat) {
      await loadConversation(activeChat.id);
    }
    await refreshConversations();
    if (docsModal && !docsModal.classList.contains("hidden")) {
      await refreshDocsManager();
    }
  }

  // Local Voice Input (STT) & Output (TTS)
  function setSpeakBtnLabel(btnEl, mode) {
    if (!btnEl) return;
    if (mode === "Stop") {
      btnEl.innerHTML =
        `<svg viewBox="0 0 24 24" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>` +
        `<span>Stop</span>`;
    } else if (mode === "Synthesizing...") {
      btnEl.innerHTML =
        `<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/></svg>` +
        `<span>Synthesizing...</span>`;
    } else {
      btnEl.innerHTML =
        `<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>` +
        `<span>Speak</span>`;
    }
  }

  function syncVoiceControls() {
    const sttAvailable = voiceStatus.stt?.available === true;
    const ttsAvailable = voiceStatus.tts?.available !== false;
    micBtn.disabled = voiceStatus.stt?.available === false;
    micBtn.title = sttAvailable
      ? "Voice input (local Whisper STT)"
      : voiceStatus.stt?.available === false
      ? "Local STT model unavailable"
      : "Checking local STT model...";

    const speakBtns = messagesContainer.querySelectorAll(".speak-action-btn");
    speakBtns.forEach((btn) => {
      btn.disabled = !ttsAvailable;
      btn.title = ttsAvailable
        ? "Read aloud with local Piper TTS"
        : "Local TTS model unavailable";
    });

    if (voiceSelect && Array.isArray(voiceStatus.tts?.voices)) {
      const voices = voiceStatus.tts.voices;
      voiceSelect.innerHTML = "";
      if (voices.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No Piper .onnx voices found";
        voiceSelect.appendChild(opt);
      } else {
        voices.forEach((v) => {
          const opt = document.createElement("option");
          opt.value = v.id;
          opt.textContent = v.name;
          voiceSelect.appendChild(opt);
        });
        voiceSelect.value = settings.voiceId || voices.find((v) => v.default)?.id || voices[0].id;
      }
    }
  }

  function stopActivePlayback() {
    if (ttsAbortController) {
      ttsAbortController.abort();
      ttsAbortController = null;
    }
    if (activeAudio) {
      activeAudio.onended = null;
      activeAudio.onerror = null;
      activeAudio.pause();
      activeAudio.src = "";
      activeAudio = null;
    }
    if (activeAudioUrl) {
      URL.revokeObjectURL(activeAudioUrl);
      activeAudioUrl = null;
    }
    if (activeSpeakBtn) {
      activeSpeakBtn.classList.remove("speaking");
      setSpeakBtnLabel(activeSpeakBtn, "Speak");
      activeSpeakBtn = null;
    }
  }

  async function toggleSpeakMessage(text, btnEl) {
    if (activeSpeakBtn === btnEl && (activeAudio || ttsAbortController)) {
      stopActivePlayback();
      return;
    }
    stopActivePlayback();

    if (voiceStatus.tts?.available === false) {
      showError("Local Piper TTS model is not available.");
      return;
    }

    const controller = new AbortController();
    ttsAbortController = controller;
    btnEl.classList.add("speaking");
    setSpeakBtnLabel(btnEl, "Synthesizing...");
    activeSpeakBtn = btnEl;

    try {
      const resp = await fetch("/api/voice/synthesize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          speed: settings.voiceSpeed,
          voice_id: settings.voiceId || undefined,
        }),
        signal: controller.signal,
      });
      if (!resp.ok) {
        let errData = {};
        try { errData = await resp.json(); } catch {}
        throw new Error(errData.error || `TTS failed (${resp.status})`);
      }

      const blob = await resp.blob();
      if (!blob || blob.size < 44) {
        throw new Error("Synthesized audio was empty.");
      }

      if (ttsAbortController !== controller) return;
      ttsAbortController = null;

      const url = URL.createObjectURL(blob);
      activeAudioUrl = url;
      const audio = new Audio(url);
      audio.preload = "auto";
      activeAudio = audio;
      setSpeakBtnLabel(btnEl, "Stop");

      audio.onended = () => {
        stopActivePlayback();
      };
      audio.onerror = () => {
        stopActivePlayback();
        showError("Browser could not decode the synthesized WAV audio.");
      };
      await audio.play();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      stopActivePlayback();
      if (err && err.name === "NotAllowedError") {
        showError("Browser blocked automatic audio playback. Click Speak on the message to listen.");
      } else {
        showError(err instanceof Error ? err.message : "Local TTS playback failed.");
      }
    }
  }

  function updateRecordingTimer() {
    const secs = Math.floor((Date.now() - recordingStartedAt) / 1000);
    const mm = String(Math.floor(secs / 60)).padStart(2, "0");
    const ss = String(secs % 60).padStart(2, "0");
    voiceTimer.textContent = `${mm}:${ss}`;
  }

  function applyTranscribedTextToBox(spokenText) {
    const clean = (spokenText || "").trim();
    if (!clean) return;
    messageInput.value = voiceBaseText ? `${voiceBaseText} ${clean}` : clean;
    resizeComposer();
    updateSendButtonState();
    messageInput.scrollTop = messageInput.scrollHeight;
  }

  async function runLiveTranscriptionPass() {
    if (
      liveTranscribeBusy ||
      cancelRecordingFlag ||
      !mediaRecorder ||
      mediaRecorder.state !== "recording" ||
      recordedChunks.length === 0 ||
      recordedChunks.length === lastLiveChunkCount
    ) {
      return;
    }

    const chunkCountAtStart = recordedChunks.length;
    const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    if (blob.size < 1200) return;

    liveTranscribeBusy = true;
    const form = new FormData();
    form.append("audio", blob, "live_recording.webm");
    if (settings.sttLanguage) form.append("language", settings.sttLanguage);

    liveTranscribePromise = (async () => {
      try {
        const res = await apiJson("/api/voice/transcribe", { method: "POST", body: form });
        if (!cancelRecordingFlag && mediaRecorder && mediaRecorder.state === "recording") {
          lastLiveChunkCount = chunkCountAtStart;
          if (res.text) {
            applyTranscribedTextToBox(res.text);
          }
        }
      } catch {
        // Ignore transient interim pass errors; final pass on stop will retry
      } finally {
        liveTranscribeBusy = false;
      }
    })();

    await liveTranscribePromise;
  }

  async function startVoiceRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Microphone recording is not supported in this browser context.");
      return;
    }
    try {
      recordingStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      showError("Microphone permission denied or no microphone detected.");
      return;
    }

    cancelRecordingFlag = false;
    recordedChunks = [];
    lastLiveChunkCount = 0;
    liveTranscribeBusy = false;
    liveTranscribePromise = null;
    voiceBaseText = messageInput.value.trim();

    const mimeCandidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"];
    const chosenMime = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m));
    mediaRecorder = chosenMime
      ? new MediaRecorder(recordingStream, { mimeType: chosenMime })
      : new MediaRecorder(recordingStream);

    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordedChunks.push(e.data);
    };

    mediaRecorder.onstop = async () => {
      clearInterval(recordingTimerId);
      recordingTimerId = null;
      if (liveTranscribeTimer) {
        clearInterval(liveTranscribeTimer);
        liveTranscribeTimer = null;
      }
      recordingStream.getTracks().forEach((t) => t.stop());
      recordingStream = null;
      micBtn.classList.remove("recording");

      if (liveTranscribePromise) {
        try {
          await liveTranscribePromise;
        } catch {
          // Ignore
        }
      }

      if (cancelRecordingFlag || recordedChunks.length === 0) {
        messageInput.value = voiceBaseText;
        resizeComposer();
        updateSendButtonState();
        voiceBanner.classList.add("hidden");
        return;
      }

      voiceBannerText.textContent = "Finalizing transcript with Whisper...";
      const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      const form = new FormData();
      form.append("audio", blob, "recording.webm");
      if (settings.sttLanguage) form.append("language", settings.sttLanguage);

      try {
        const res = await apiJson("/api/voice/transcribe", { method: "POST", body: form });
        voiceBanner.classList.add("hidden");
        if (res.text) {
          applyTranscribedTextToBox(res.text);
          if (settings.voiceAutoSend && !isGenerating) {
            sendMessage();
          } else {
            messageInput.focus();
          }
        } else if (!messageInput.value.trim()) {
          showError("No speech detected in the recording.");
        }
      } catch (err) {
        voiceBanner.classList.add("hidden");
        showError(err instanceof Error ? err.message : "Local transcription failed.");
      }
    };

    mediaRecorder.start(250);
    micBtn.classList.add("recording");
    voiceBannerText.textContent = "Listening... text appears as you speak (click Mic to finish)";
    recordingStartedAt = Date.now();
    updateRecordingTimer();
    recordingTimerId = setInterval(updateRecordingTimer, 500);
    liveTranscribeTimer = setInterval(runLiveTranscriptionPass, 1200);
    voiceBanner.classList.remove("hidden");
  }

  function stopVoiceRecording(cancel = false) {
    cancelRecordingFlag = cancel;
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
  }

  function toggleVoiceRecording() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      stopVoiceRecording(false);
    } else {
      startVoiceRecording();
    }
  }

  // Health & Performance Dashboard
  async function checkHealth() {
    try {
      const data = await apiJson("/api/health");
      if (data.voice) voiceStatus = data.voice;
      syncVoiceControls();

      if (data.llm_online) {
        statusDot.className = "status-dot online";
        const modelLabel = data.model || "OpenSet LLM 2B";
        statusText.textContent = `Online · ${modelLabel}`;
        modelBadgeEl.querySelector("span").textContent = `${modelLabel} · Local`;
      } else {
        statusDot.className = "status-dot offline";
        statusText.textContent = "OpenSet LLM offline (port 8080)";
      }
    } catch {
      statusDot.className = "status-dot offline";
      statusText.textContent = "Backend unreachable";
    }
  }

  function renderThroughputChart(runs) {
    const llmRuns = runs.filter(
      (r) => (r.kind === "chat" || r.kind === "chat_stream") && r.status === "ok" && r.tokens_per_sec
    );
    const slice = llmRuns.slice(-20);
    chartTpsMeta.textContent = `Last ${slice.length} LLM runs`;

    if (slice.length === 0) {
      tpsChartWrap.innerHTML =
        '<div class="chart-empty">Send a chat message to record local inference throughput.</div>';
      return;
    }

    const width = 560;
    const height = 170;
    const padL = 34;
    const padR = 12;
    const padT = 14;
    const padB = 24;
    const innerW = width - padL - padR;
    const innerH = height - padT - padB;
    const maxVal = Math.max(10, ...slice.map((r) => Number(r.tokens_per_sec || 0))) * 1.15;
    const barGap = 6;
    const barW = Math.max(10, Math.min(34, (innerW - barGap * (slice.length - 1)) / slice.length));

    const bars = slice
      .map((run, idx) => {
        const val = Number(run.tokens_per_sec || 0);
        const h = Math.max(2, (val / maxVal) * innerH);
        const x = padL + idx * (barW + barGap);
        const y = padT + innerH - h;
        return `
          <g>
            <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="var(--accent)" opacity="0.88">
              <title>${val} tok/s · TTFT ${Math.round(run.ttft_ms || 0)}ms</title>
            </rect>
            <text x="${(x + barW / 2).toFixed(1)}" y="${Math.max(11, y - 4).toFixed(1)}" text-anchor="middle" font-size="9" fill="var(--text-secondary)">${val.toFixed(0)}</text>
          </g>
        `;
      })
      .join("");

    tpsChartWrap.innerHTML = `
      <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Generation speed chart">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + innerH}" stroke="var(--border-strong)" stroke-width="1"/>
        <line x1="${padL}" y1="${padT + innerH}" x2="${width - padR}" y2="${padT + innerH}" stroke="var(--border-strong)" stroke-width="1"/>
        <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" font-size="9" fill="var(--text-muted)">${Math.round(maxVal)}</text>
        <text x="${padL - 6}" y="${padT + innerH}" text-anchor="end" font-size="9" fill="var(--text-muted)">0</text>
        ${bars}
      </svg>
    `;
  }

  async function loadDashboardMetrics() {
    try {
      const data = await apiJson("/api/metrics?limit=30");
      const sys = data.system || {};
      const sum = data.summary || {};
      const llm = data.llm || {};
      const voice = data.voice || {};
      const docs = data.documents || {};
      const ocr = data.ocr || {};
      const vec = data.vector_store || {};

      kpiAvgTps.textContent = `${sum.avg_tokens_per_sec || 0} tok/s`;
      kpiPeakTps.textContent = `Peak: ${sum.peak_tokens_per_sec || 0} tok/s · ${sum.llm_runs || 0} runs`;

      kpiAvgTtft.textContent = `${sum.avg_ttft_ms || 0} ms`;
      kpiAvgTotal.textContent = `Avg total: ${sum.avg_total_ms || 0} ms`;

      kpiCpu.textContent = `${sys.cpu_percent ?? "--"} %`;
      kpiCores.textContent = `${sys.cpu_cores_physical || "-"} physical / ${sys.cpu_cores_logical || "-"} logical`;

      kpiRam.textContent = `${sys.ram_used_gb ?? "--"} / ${sys.ram_total_gb ?? "--"} GB`;
      const llmRss = sys.llm_process ? `LLM RSS: ${sys.llm_process.rss_mb} MB` : "LLM proc: offline";
      kpiRamProc.textContent = `${llmRss} · Flask: ${sys.flask_rss_mb ?? "--"} MB`;

      uptimeMeta.textContent = `Uptime: ${formatUptime(sys.uptime_seconds || 0)}`;

      engineStatusList.innerHTML = `
        <div class="engine-row">
          <div class="engine-row-left">
            <span class="engine-row-title">OpenSet LLM (${escapeHtml(llm.model || "openset-llm-2b")})</span>
            <span class="engine-row-sub">${escapeHtml(llm.url || "")} · ctx ${llm.meta?.n_ctx || 4096}</span>
          </div>
          <span class="${llm.online ? "badge-ok" : "badge-err"}">${llm.online ? "Online" : "Offline"}</span>
        </div>
        <div class="engine-row">
          <div class="engine-row-left">
            <span class="engine-row-title">Local STT (${escapeHtml(voice.stt?.model || "none")})</span>
            <span class="engine-row-sub">${escapeHtml(voice.stt?.engine || "")} · Avg ${sum.avg_stt_ms || 0} ms</span>
          </div>
          <span class="${voice.stt?.available ? "badge-ok" : "badge-err"}">${voice.stt?.available ? "Ready" : "Missing"}</span>
        </div>
        <div class="engine-row">
          <div class="engine-row-left">
            <span class="engine-row-title">Local TTS (${escapeHtml(voice.tts?.model || "none")})</span>
            <span class="engine-row-sub">${escapeHtml(voice.tts?.engine || "")} · Avg ${sum.avg_tts_ms || 0} ms</span>
          </div>
          <span class="${voice.tts?.available ? "badge-ok" : "badge-err"}">${voice.tts?.available ? "Ready" : "Missing"}</span>
        </div>
        <div class="engine-row">
          <div class="engine-row-left">
            <span class="engine-row-title">FAISS Vector Store (${escapeHtml(vec.model || "bge-small-en-v1.5")})</span>
            <span class="engine-row-sub">${vec.indexed_vectors || 0} vectors · ${escapeHtml(vec.engine || "")}</span>
          </div>
          <span class="${vec.available ? "badge-ok" : "badge-err"}">${vec.available ? "Ready" : "Missing"}</span>
        </div>
        <div class="engine-row">
          <div class="engine-row-left">
            <span class="engine-row-title">Tesseract OCR &amp; PyMuPDF</span>
            <span class="engine-row-sub">${ocr.available ? `v${escapeHtml(ocr.tesseract_version || "ready")}` : "Install tesseract-ocr for scanned PDFs"}</span>
          </div>
          <span class="${ocr.available ? "badge-ok" : "badge-err"}">${ocr.available ? "Ready" : "Missing"}</span>
        </div>
        <div class="engine-row">
          <div class="engine-row-left">
            <span class="engine-row-title">Local Knowledge &amp; History (SQLite)</span>
            <span class="engine-row-sub">${sum.conversation_count || 0} chats · ${docs.document_count || 0} docs (${docs.chunk_count || 0} chunks, ${formatBytes(docs.total_bytes || 0)})</span>
          </div>
          <span class="badge-ok">Offline</span>
        </div>
      `;

      const runs = data.recent_runs || [];
      renderThroughputChart(runs);
      runsCountMeta.textContent = `${sum.total_runs || 0} total runs`;

      if (runs.length === 0) {
        runsTableBody.innerHTML =
          '<tr><td colspan="7" class="table-empty">No telemetry recorded yet.</td></tr>';
      } else {
        runsTableBody.innerHTML = [...runs]
          .reverse()
          .map((r) => {
            const tokensStr =
              r.prompt_tokens != null || r.completion_tokens != null
                ? `${r.prompt_tokens ?? "-"} / ${r.completion_tokens ?? "-"}`
                : r.total_tokens != null
                ? `${r.total_tokens} chunks`
                : "-";
            return `
              <tr>
                <td>${escapeHtml(r.kind)}</td>
                <td>${escapeHtml(r.model || "-")}</td>
                <td>${escapeHtml(tokensStr)}</td>
                <td>${r.ttft_ms != null ? `${Math.round(r.ttft_ms)} ms` : "-"}</td>
                <td>${Math.round(r.total_ms || 0)} ms</td>
                <td>${r.tokens_per_sec != null ? `${r.tokens_per_sec} tok/s` : "-"}</td>
                <td><span class="${r.status === "ok" ? "badge-ok" : "badge-err"}">${escapeHtml(r.status)}</span></td>
              </tr>
            `;
          })
          .join("");
      }
    } catch {
      // Ignore transient refresh failure
    }
  }

  // Composer Sizing & Input
  function resizeComposer() {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 180)}px`;
  }

  function updateSendButtonState() {
    sendBtn.disabled = isGenerating || messageInput.value.trim().length === 0;
  }

  // Modals: Settings, Memory & Document Manager
  async function refreshMemoryPreview() {
    if (!memoryPreviewText || !activeChatId) return;
    try {
      const data = await apiJson(`/api/conversations/${encodeURIComponent(activeChatId)}/memory`);
      if (data.memory?.summary_text) {
        memoryPreviewText.textContent = `${data.memory.summary_text} (${data.memory.covered_message_count} turns compacted)`;
      } else {
        memoryPreviewText.textContent = "No summarized memory yet for this conversation.";
      }
    } catch {
      memoryPreviewText.textContent = "Memory status unavailable.";
    }
  }

  function openSettingsModal() {
    systemPromptInput.value = settings.systemPrompt;
    temperatureInput.value = String(settings.temperature);
    temperatureValue.textContent = String(settings.temperature);
    maxTokensInput.value = String(settings.maxTokens);
    voiceSpeedInput.value = String(settings.voiceSpeed);
    voiceSpeedValue.textContent = `${settings.voiceSpeed}x`;
    if (voiceSelect && settings.voiceId) voiceSelect.value = settings.voiceId;
    if (sttLangSelect) sttLangSelect.value = settings.sttLanguage || "en";
    if (memoryToggleInput) memoryToggleInput.checked = Boolean(settings.useMemory);
    streamToggleInput.checked = Boolean(settings.streamResponses);
    voiceAutosendInput.checked = Boolean(settings.voiceAutoSend);
    settingsModal.classList.remove("hidden");
    refreshMemoryPreview();
  }

  function closeSettingsModal() {
    settingsModal.classList.add("hidden");
  }

  function updateSummaryInputsVisibility() {
    if (!summaryModeSelect) return;
    const mode = summaryModeSelect.value;
    if (summaryPagesRow) {
      summaryPagesRow.classList.toggle("hidden", mode === "compare");
    }
    if (summaryTopicInput) {
      summaryTopicInput.placeholder =
        mode === "topic"
          ? "Enter topic to focus on (required for topic summary)"
          : mode === "section"
            ? "Optional section/chapter heading (e.g. Chapter 2)"
            : "Optional focus or keyword";
    }
  }

  async function refreshDocsManager() {
    if (!docsManagerList) return;
    const showAll = Boolean(docsShowAllInput?.checked);
    const url = showAll
      ? "/api/documents?all=true"
      : `/api/documents?conversation_id=${encodeURIComponent(activeChatId || "")}`;
    const data = await apiJson(url);
    workspaceDocs = data.documents || [];

    if (workspaceDocs.length === 0) {
      docsManagerList.innerHTML = '<div class="chart-empty">No documents uploaded yet. Upload a PDF or scanned image to begin.</div>';
      return;
    }

    docsManagerList.innerHTML = "";
    for (const doc of workspaceDocs) {
      const row = document.createElement("div");
      row.className = "doc-manager-row";
      const checked = selectedDocIds.has(doc.id);
      const badge =
        doc.status === "processing"
          ? '<span class="doc-badge processing">Processing</span>'
          : doc.status === "error"
            ? `<span class="doc-badge err" title="${escapeHtml(doc.error || "Document indexing failed")}">Error</span>`
            : `<span class="doc-badge ocr">${escapeHtml((doc.extraction_method || "pypdf").toUpperCase())}</span>`;
      row.innerHTML = `
        <label class="doc-row-main">
          <input type="checkbox" class="doc-row-check" ${checked && doc.status !== "error" ? "checked" : ""} ${doc.status === "error" ? "disabled" : ""}>
          <div class="doc-row-info">
            <span class="doc-row-title">${escapeHtml(doc.filename)} ${badge}</span>
            <span class="doc-row-sub">${doc.page_count} pages (${doc.ocr_pages || 0} OCR) · ${doc.chunk_count} chunks · ${formatBytes(doc.file_size)}</span>
          </div>
        </label>
        <button type="button" class="danger-outline-btn doc-row-del">Delete</button>
      `;
      const cb = row.querySelector(".doc-row-check");
      cb.addEventListener("change", () => {
        if (cb.checked) selectedDocIds.add(doc.id);
        else selectedDocIds.delete(doc.id);
        renderAttachments();
      });
      row.querySelector(".doc-row-del").addEventListener("click", () => deleteDocument(doc.id));
      docsManagerList.appendChild(row);
    }
  }

  async function openDocsModal(presetMode = null) {
    if (!docsModal) return;
    if (presetMode && summaryModeSelect) {
      summaryModeSelect.value = presetMode;
    }
    updateSummaryInputsVisibility();
    docsModal.classList.remove("hidden");
    await refreshDocsManager().catch(() => {});
  }

  function closeDocsModal() {
    docsModal?.classList.add("hidden");
  }

  function formatSummaryProgressText(ev) {
    const stage = ev?.stage || "starting";
    const step = ev?.step || 0;
    const total = ev?.total || 1;
    if (stage === "map") return `Analyzing document locally (part ${step} of ${total})...`;
    if (stage === "map_doc") return `Summarizing ${ev?.filename || `document ${step}`} (${step} of ${total})...`;
    if (stage === "reduce_fold") return `Combining intermediate notes (${step} of ${total})...`;
    if (stage === "reduce") return "Synthesizing final structured summary...";
    if (stage === "single_pass") return "Generating summary from document excerpts...";
    return "Preparing document excerpts locally...";
  }

  async function runDocumentSummary() {
    if (!activeChatId || !runSummaryBtn || isGenerating) return;
    const mode = summaryModeSelect?.value || "short";
    const allKnownDocs = [...(activeChat?.documents || []), ...workspaceDocs];
    const byId = new Map(allKnownDocs.map((d) => [d.id, d]));

    let docIds = getSelectedDocumentIds().filter((id) => {
      const doc = byId.get(id);
      return !doc || doc.status === "ready";
    });
    if (!docIds.length) {
      docIds = (activeChat?.documents || []).filter((d) => d.status === "ready").map((d) => d.id);
    }

    if (!docIds.length) {
      summaryStatusText.textContent = "No ready documents selected. Upload a PDF or wait for indexing to finish.";
      return;
    }
    if (mode === "compare" && docIds.length < 2) {
      summaryStatusText.textContent = "Please select at least 2 ready documents to compare.";
      return;
    }
    if (mode === "topic" && !(summaryTopicInput?.value || "").trim()) {
      summaryStatusText.textContent = "Please enter a topic for Topic-Focused Summary.";
      return;
    }

    const targetChatId = activeChatId;
    const topicVal = summaryTopicInput?.value.trim() || "";
    const pageStartVal = summaryPageStart?.value || undefined;
    const pageEndVal = summaryPageEnd?.value || undefined;

    runSummaryBtn.disabled = true;
    summaryStatusText.textContent = "Starting local summarization in chat...";
    closeDocsModal();
    switchView("chat");
    hideError();
    setGenerating(true);

    const controller = new AbortController();
    activeAbortController = controller;

    const docNames = docIds.map((id) => byId.get(id)?.filename).filter(Boolean).join(", ");
    const tempUserMsg = {
      role: "user",
      content: `[${mode.replace("_", " ").toUpperCase()}] ${docNames || "Selected Documents"}${topicVal ? ` — ${topicVal}` : ""}`,
      timestamp: new Date().toISOString(),
      _tempSummary: true,
    };
    const tempAsstMsg = {
      role: "assistant",
      content: "",
      sources: [],
      metrics: null,
      streaming: true,
      timestamp: new Date().toISOString(),
      _tempSummary: true,
    };
    activeChat.messages.push(tempUserMsg, tempAsstMsg);
    renderMessages();

    const rows = messagesContainer.querySelectorAll(".message-row.assistant");
    const lastRow = rows[rows.length - 1];
    const bubbleEl = lastRow ? lastRow.querySelector(".bubble") : null;
    const updateProgressBubble = (label) => {
      if (!bubbleEl) return;
      bubbleEl.innerHTML = `
        <div class="loading-bubble" style="padding:0">
          <div class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></div>
          <span class="loading-label">${escapeHtml(label)}</span>
        </div>`;
      scrollToBottom();
    };
    updateProgressBubble("Preparing document excerpts locally...");

    try {
      const resp = await fetch("/api/documents/summarize/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id: targetChatId,
          document_ids: docIds,
          mode,
          topic: topicVal,
          section_query: topicVal,
          page_start: pageStartVal,
          page_end: pageEndVal,
          save_to_chat: true,
        }),
        signal: controller.signal,
      });

      if (!resp.ok || !resp.body) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.error || `Summarization failed (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamError = null;
      let doneResult = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let eventType = "message";
          const dataLines = [];
          for (const ln of lines) {
            if (ln.startsWith("event:")) eventType = ln.slice(6).trim();
            else if (ln.startsWith("data:")) dataLines.push(ln.slice(5).trim());
          }
          if (!dataLines.length) continue;
          let parsed = {};
          try {
            parsed = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }
          if (eventType === "progress") {
            const label = formatSummaryProgressText(parsed);
            summaryStatusText.textContent = label;
            updateProgressBubble(label);
          } else if (eventType === "done") {
            doneResult = parsed;
          } else if (eventType === "error") {
            streamError = parsed.error || "Summarization failed.";
          }
        }
      }

      if (streamError) {
        throw new Error(streamError);
      }

      if (doneResult) {
        summaryStatusText.textContent = `Done (${doneResult.strategy}, ${doneResult.batches} batch(es), ${Math.round(doneResult.total_ms || 0)} ms).`;
      }
      await refreshConversations();
      if (activeChat && activeChat.id === targetChatId) {
        await loadConversation(targetChatId);
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (activeChat && activeChat.id === targetChatId) {
        activeChat.messages = activeChat.messages.filter((m) => !m._tempSummary);
        renderMessages();
      }
      const msg = err instanceof Error ? err.message : "Summarization failed.";
      summaryStatusText.textContent = msg;
      showError(msg);
    } finally {
      activeAbortController = null;
      setGenerating(false);
      runSummaryBtn.disabled = false;
    }
  }

  function openRenameModal(chat) {
    renameTargetId = chat.id;
    renameInput.value = chat.title || "";
    renameModal.classList.remove("hidden");
    setTimeout(() => renameInput.select(), 20);
  }

  function closeRenameModal() {
    renameModal.classList.add("hidden");
    renameTargetId = null;
  }

  function openConfirmModal(title, message, onAccept) {
    confirmTitle.textContent = title;
    confirmMessage.textContent = message;
    confirmCallback = onAccept;
    confirmModal.classList.remove("hidden");
  }

  function closeConfirmModal() {
    confirmModal.classList.add("hidden");
    confirmCallback = null;
  }

  // Event Listeners
  openSidebarBtn.addEventListener("click", openSidebar);
  closeSidebarBtn.addEventListener("click", closeSidebar);
  sidebarBackdrop.addEventListener("click", closeSidebar);

  newChatBtn.addEventListener("click", createNewChat);
  headerNewChatBtn.addEventListener("click", createNewChat);
  clearChatBtn.addEventListener("click", clearCurrentChat);
  exportChatBtn.addEventListener("click", exportActiveChat);

  tabChatBtn.addEventListener("click", () => switchView("chat"));
  tabDashboardBtn.addEventListener("click", () => switchView("dashboard"));
  dashboardNavBtn.addEventListener("click", () => switchView("dashboard"));

  let searchTimer = null;
  chatSearchInput.addEventListener("input", () => {
    searchQuery = chatSearchInput.value.trim();
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      refreshConversations(searchQuery).catch(() => {});
    }, 180);
  });

  chatTitleEl.addEventListener("click", () => {
    if (activeChat) openRenameModal(activeChat);
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });

  stopBtn.addEventListener("click", stopGeneration);
  retryBtn.addEventListener("click", retryLastMessage);
  dismissErrorBtn.addEventListener("click", hideError);

  attachPdfBtn.addEventListener("click", () => pdfFileInput.click());
  pdfFileInput.addEventListener("change", () => {
    if (pdfFileInput.files?.length) {
      const files = Array.from(pdfFileInput.files);
      pdfFileInput.value = "";
      uploadPdfFiles(files);
    }
  });

  // Drag & Drop PDF
  let dragDepth = 0;
  dropZone.addEventListener("dragenter", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      dragDepth += 1;
      dropOverlay.classList.remove("hidden");
    }
  });
  dropZone.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  dropZone.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.classList.add("hidden");
  });
  dropZone.addEventListener("drop", (e) => {
    dragDepth = 0;
    dropOverlay.classList.add("hidden");
    if (e.dataTransfer?.files?.length) {
      e.preventDefault();
      uploadPdfFiles(Array.from(e.dataTransfer.files));
    }
  });

  // Voice Listeners
  micBtn.addEventListener("click", toggleVoiceRecording);
  voiceCancelBtn.addEventListener("click", () => stopVoiceRecording(true));
  autoSpeakBtn.addEventListener("click", () => {
    unlockAudioPlayback();
    settings.autoSpeak = !settings.autoSpeak;
    saveSettingsToStorage();
    updateAutoSpeakButton();
    if (!settings.autoSpeak) {
      stopActivePlayback();
    }
  });

  messageInput.addEventListener("input", () => {
    resizeComposer();
    updateSendButtonState();
  });

  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  messagesContainer.addEventListener("click", (e) => {
    const copyCodeBtn = e.target.closest(".copy-code-btn");
    if (copyCodeBtn) {
      const codeEl = copyCodeBtn.closest(".code-block")?.querySelector("pre code");
      if (codeEl) copyText(codeEl.textContent || "", copyCodeBtn);
      return;
    }
    const copyMathBtn = e.target.closest(".copy-math-btn");
    if (copyMathBtn) {
      const latex = copyMathBtn.closest(".math-block")?.dataset?.latex;
      if (latex) copyText(latex, copyMathBtn);
    }
  });

  engineStatusBtn.addEventListener("click", checkHealth);

  themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    applyTheme(current === "light" ? "dark" : "light");
  });

  // Dashboard Events
  refreshMetricsBtn.addEventListener("click", loadDashboardMetrics);
  resetMetricsBtn.addEventListener("click", () => {
    openConfirmModal(
      "Reset performance metrics?",
      "This clears recorded latency and throughput history.",
      async () => {
        await apiJson("/api/metrics", { method: "DELETE" });
        await loadDashboardMetrics();
      }
    );
  });

  // Settings Events
  settingsBtn.addEventListener("click", openSettingsModal);
  closeSettingsBtn.addEventListener("click", closeSettingsModal);
  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) closeSettingsModal();
  });

  temperatureInput.addEventListener("input", () => {
    temperatureValue.textContent = temperatureInput.value;
  });

  voiceSpeedInput.addEventListener("input", () => {
    voiceSpeedValue.textContent = `${voiceSpeedInput.value}x`;
  });

  saveSettingsBtn.addEventListener("click", () => {
    settings = {
      ...settings,
      systemPrompt: systemPromptInput.value.trim() || DEFAULT_SETTINGS.systemPrompt,
      temperature: Number(temperatureInput.value) || DEFAULT_SETTINGS.temperature,
      maxTokens: Math.min(4096, Math.max(64, Number(maxTokensInput.value) || 1024)),
      voiceSpeed: Number(voiceSpeedInput.value) || 1.0,
      voiceId: voiceSelect ? voiceSelect.value : settings.voiceId,
      sttLanguage: sttLangSelect ? sttLangSelect.value : settings.sttLanguage,
      useMemory: memoryToggleInput ? memoryToggleInput.checked : settings.useMemory,
      streamResponses: streamToggleInput.checked,
      voiceAutoSend: voiceAutosendInput.checked,
    };
    saveSettingsToStorage();
    closeSettingsModal();
  });

  if (summarizeMemoryBtn) {
    summarizeMemoryBtn.addEventListener("click", async () => {
      if (!activeChatId) return;
      summarizeMemoryBtn.disabled = true;
      memoryPreviewText.textContent = "Summarizing conversation memory locally...";
      try {
        await apiJson(`/api/conversations/${encodeURIComponent(activeChatId)}/memory/summarize`, {
          method: "POST",
        });
        await refreshMemoryPreview();
      } catch (err) {
        memoryPreviewText.textContent = err instanceof Error ? err.message : "Failed to summarize memory.";
      } finally {
        summarizeMemoryBtn.disabled = false;
      }
    });
  }

  if (clearMemoryBtn) {
    clearMemoryBtn.addEventListener("click", async () => {
      if (!activeChatId) return;
      await apiJson(`/api/conversations/${encodeURIComponent(activeChatId)}/memory`, {
        method: "DELETE",
      });
      await refreshMemoryPreview();
    });
  }

  // Document Manager & Summary Events
  if (docsManagerBtn) docsManagerBtn.addEventListener("click", () => openDocsModal());
  if (closeDocsModalBtn) closeDocsModalBtn.addEventListener("click", closeDocsModal);
  if (docsModal) {
    docsModal.addEventListener("click", (e) => {
      if (e.target === docsModal) closeDocsModal();
    });
  }
  if (docsShowAllInput) docsShowAllInput.addEventListener("change", () => refreshDocsManager().catch(() => {}));
  if (docsUploadMoreBtn) docsUploadMoreBtn.addEventListener("click", () => pdfFileInput.click());
  if (summaryModeSelect) summaryModeSelect.addEventListener("change", updateSummaryInputsVisibility);
  if (runSummaryBtn) runSummaryBtn.addEventListener("click", runDocumentSummary);
  if (quickSummarizeBtn) quickSummarizeBtn.addEventListener("click", () => openDocsModal("short"));
  if (quickCompareBtn) quickCompareBtn.addEventListener("click", () => openDocsModal("compare"));

  resetSettingsBtn.addEventListener("click", () => {
    settings = { ...DEFAULT_SETTINGS };
    systemPromptInput.value = settings.systemPrompt;
    temperatureInput.value = String(settings.temperature);
    temperatureValue.textContent = String(settings.temperature);
    maxTokensInput.value = String(settings.maxTokens);
    voiceSpeedInput.value = String(settings.voiceSpeed);
    voiceSpeedValue.textContent = `${settings.voiceSpeed}x`;
    streamToggleInput.checked = settings.streamResponses;
    voiceAutosendInput.checked = settings.voiceAutoSend;
    updateAutoSpeakButton();
  });

  clearAllHistoryBtn.addEventListener("click", () => {
    closeSettingsModal();
    openConfirmModal(
      "Delete all conversations?",
      "This permanently deletes every saved conversation and PDF index stored locally.",
      clearAllChats
    );
  });

  // Rename Modal Events
  closeRenameBtn.addEventListener("click", closeRenameModal);
  cancelRenameBtn.addEventListener("click", closeRenameModal);
  renameModal.addEventListener("click", (e) => {
    if (e.target === renameModal) closeRenameModal();
  });
  saveRenameBtn.addEventListener("click", async () => {
    const newTitle = renameInput.value.trim();
    if (!renameTargetId || !newTitle) return;
    await apiJson(`/api/conversations/${encodeURIComponent(renameTargetId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: newTitle }),
    });
    const editedId = renameTargetId;
    closeRenameModal();
    await refreshConversations();
    if (editedId === activeChatId) {
      await loadConversation(editedId);
    }
  });
  renameInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      saveRenameBtn.click();
    }
  });

  // Confirm Modal Events
  closeConfirmBtn.addEventListener("click", closeConfirmModal);
  cancelConfirmBtn.addEventListener("click", closeConfirmModal);
  confirmModal.addEventListener("click", (e) => {
    if (e.target === confirmModal) closeConfirmModal();
  });
  acceptConfirmBtn.addEventListener("click", async () => {
    const fn = confirmCallback;
    closeConfirmModal();
    if (typeof fn === "function") await fn();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!settingsModal.classList.contains("hidden")) closeSettingsModal();
      if (!renameModal.classList.contains("hidden")) closeRenameModal();
      if (!confirmModal.classList.contains("hidden")) closeConfirmModal();
      if (docsModal && !docsModal.classList.contains("hidden")) closeDocsModal();
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      createNewChat();
    }
  });

  // Initialize
  loadSettings();
  updateSendButtonState();
  initializeWorkspace().catch((err) => {
    showError(err instanceof Error ? err.message : "Failed to initialize workspace.");
  });
  setInterval(checkHealth, 30000);
})();
