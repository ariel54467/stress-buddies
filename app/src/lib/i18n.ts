"use client";

// UI text in English and 繁體中文. The language setting (auto / en / zh / mixed) lives in localStorage:
// auto follows the phone's language; "mixed" = 中文 screens with the English technical terms the
// slides use (the buddy's own lines mix the two, see the persona on the API side).

import { useMemo, useSyncExternalStore } from "react";

export type LangChoice = "auto" | "en" | "zh" | "mixed";
export type UiLang = "en" | "zh";
const KEY = "sb.lang";
const listeners = new Set<() => void>();

function subscribe(cb: () => void) {
  listeners.add(cb);
  const onStorage = (e: StorageEvent) => e.key === KEY && cb();
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(cb);
    window.removeEventListener("storage", onStorage);
  };
}

export function getLangChoice(): LangChoice {
  try {
    const v = localStorage.getItem(KEY);
    return v === "en" || v === "zh" || v === "mixed" ? v : "auto";
  } catch {
    return "auto";
  }
}

export function setLangChoice(v: LangChoice) {
  try {
    if (v === "auto") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, v);
  } catch {
    /* private mode */
  }
  listeners.forEach((cb) => cb());
}

export function uiLangOf(choice: LangChoice): UiLang {
  if (choice === "en") return "en";
  if (choice === "zh" || choice === "mixed") return "zh";
  return typeof navigator !== "undefined" && navigator.language?.toLowerCase().startsWith("zh") ? "zh" : "en";
}

export function useLang(): { choice: LangChoice; ui: UiLang } {
  const choice = useSyncExternalStore(subscribe, getLangChoice, () => "auto" as LangChoice);
  const ui = useSyncExternalStore(subscribe, () => uiLangOf(getLangChoice()), () => "en" as UiLang);
  return useMemo(() => ({ choice, ui }), [choice, ui]);
}

// "auto" follows how the user writes: the most common language of their last 5 chat messages (the API
// detects it), so one 中文 question doesn't flip everything; on a tie the latest wins.
const WRITES_KEY = "sb.writes";
const WRITES_KEPT = 5;
type Written = "en" | "zh" | "mixed";
const isWritten = (v: unknown): v is Written => v === "en" || v === "zh" || v === "mixed";

function readWritten(): Written[] {
  try {
    const v = JSON.parse(localStorage.getItem(WRITES_KEY) ?? "[]");
    return Array.isArray(v) ? v.filter(isWritten) : [];
  } catch {
    return [];
  }
}

export function rememberWriting(lang: string) {
  if (!isWritten(lang)) return;
  try {
    localStorage.setItem(WRITES_KEY, JSON.stringify([...readWritten(), lang].slice(-WRITES_KEPT)));
  } catch {
    /* private mode */
  }
  listeners.forEach((cb) => cb());
}

function lastWritten(): Written | null {
  const seen = readWritten();
  let best: Written | null = null;
  let bestCount = 0;
  for (let i = seen.length - 1; i >= 0; i--) {
    const n = seen.filter((x) => x === seen[i]).length;
    if (n > bestCount) [best, bestCount] = [seen[i], n];
  }
  return best;
}

/** The language of the buddy's own lines: the setting, or (auto) how you write, or the app's language. */
export function useBuddyLang(): "en" | "zh" | "mixed" {
  const { choice, ui } = useLang();
  const written = useSyncExternalStore(subscribe, lastWritten, () => null);
  return choice !== "auto" ? choice : (written ?? ui);
}

export function useT() {
  const { ui } = useLang();
  return ui === "zh" ? zh : en;
}

const en = {
  appName: "Stress Buddies",
  nav: { today: "Today", chat: "Chat", quiz: "Quiz", progress: "Progress", me: "Me" },
  common: {
    retry: "Try again",
    cancel: "Cancel",
    delete: "Delete",
    save: "Save",
    saved: "Saved ✓",
    back: "Back",
    loading: "Loading…",
    page: (p: number) => `p. ${p}`,
    minutes: (m: number) => `${m} min`,
  },
  errors: {
    network: "I can't reach my brain right now 🧠🔌 The API isn't answering. Is it running?",
    notFound: "Hmm, I can't find that anymore. Maybe it was deleted?",
    tooBig: "That PDF is too chunky for me (max 30 MB). Try splitting it?",
    notPdf: "I can only read PDF files for now 📄",
    badPdf: (d: string) => `I couldn't read that PDF: ${d}`,
    signedOut: "Your session ended. Log in again and we're back in business.",
    forbidden: "That's not yours to open 🙈",
    invalid: (d: string) => `Something in that request looks off: ${d}`,
    server: (code: number) => `Oops, I tripped over something on my side (error ${code}). Try again?`,
    tooMany: "Whoa, too many tries. Take a 15-minute breather ☕",
    taken: "That username is taken. Try another?",
    wrongLogin: "Wrong username or password 🤔",
    inviteNeeded: "This Stress Buddies needs an invite code. Ask whoever runs it.",
  },
  page: {
    errorTitle: "Oops, I dropped my notes 📚💥",
    errorBody: "Something broke on this screen. It's not you, it's me.",
    notFoundTitle: "This page skipped class 🙈",
    notFoundBody: "I can't find what you're looking for.",
    home: "Back to Today",
  },
  auth: {
    signup: "Sign up",
    login: "Log in",
    username: "Username",
    usernameHelp: "3-32 letters, digits, - or _",
    password: "Password",
    passwordHelp: "At least 8 characters",
    invite: "Invite code",
    createAccount: "Create my account",
    logIn: "Log in",
    expired: "Your session ended. Log in again and we're back in business.",
    consent:
      "I'm OK with my answers (topic, right/wrong, time) and the study tips I get being used to improve this class project's models. Sometimes the buddy tries a different study method to learn what works. I can delete everything anytime (Me → Delete my account).",
  },
  welcome: {
    hi: "Hey, I'm your study buddy 👋",
    lead: "I read your lecture notes, quiz you, and notice what you're about to forget before the exam does.",
    points: [
      "📄 Upload a lecture PDF, ask me anything about it (English or 中文)",
      "🎯 Quick quizzes, fading topics first",
      "📈 See what you've really mastered",
    ],
    nameLabel: "What should I call you?",
    namePh: "e.g. Ryl",
    go: "Let's go",
    privacy: "Your chats aren't stored. Mood tracking is off unless you turn it on.",
  },
  today: {
    greet: { morning: "Good morning", afternoon: "Good afternoon", evening: "Good evening", night: "Still up" },
    examIn: (d: number) => (d === 0 ? "Exam is today. You've got this 💪" : d === 1 ? "Exam tomorrow!" : `Exam in ${d} days`),
    firstTitle: "First, feed me your notes 📄",
    firstBody: "Upload a lecture PDF. I'll read it, make quiz questions, and start tracking what you remember.",
    firstCta: "Upload a lecture PDF",
    planTitle: "Buddy's plan for right now",
    why: "Why",
    start: (m: number) => `Start ${m}-min session`,
    studyAnyway: "Study anyway",
    breakOk: "Break taken ✓",
    focus: "Focus",
    reviewsTitle: "Today's reviews",
    reviewsLead: "Topics you're starting to forget, weakest first.",
    review: "Review",
    remember: (p: string) => `${p} chance you still remember it`,
    noAnswersYet: "Nothing to review yet. Answer a few quiz questions and I'll start tracking what fades.",
    allCaughtUp: "All caught up ✨ Nothing is fading right now.",
    soonTitle: "Coming up this week",
    soonItem: (day: string) => `review ${day}`,
    laterToday: "later today",
    then: (x: string) => `then ${x}`,
    energy: ["dead", "low", "okay", "good", "full"],
    stress: { 1: "😌 chill", 3: "😐 normal", 5: "😰 stressed" } as Record<number, string>,
    stressQ: "Stress?",
    changeCheckin: "Change",
    nudgeCta: "2-min review",
    reread: (page: number) => `📄 reread p. ${page}`,
    whyShown: "Why you're seeing this",
    winsTitle: "Wins",
    checkinPrivacy: "Not stored unless mood tracking is on (Me).",
  },
  quiz: {
    title: "Quiz",
    noDocs: "No notes yet",
    noDocsBody: "Upload a lecture PDF and I'll turn it into questions.",
    upload: "Upload a PDF",
    makeTitle: "Let me write your questions ✍️",
    makeBody: (n: number) => `I have ${n} PDF${n === 1 ? "" : "s"} without questions yet.`,
    make: "Make my quiz",
    making: "Writing questions… (with Claude this can take a minute)",
    madeNone: "I couldn't make questions from that PDF. Is it mostly pictures?",
    noneLeft: "You've answered everything recently 🎉",
    noneLeftBody: "Questions you got right come back after a break. Check Today for reviews.",
    progress: (i: number, n: number) => `Question ${i} of ${n}`,
    whyThis: "Why this one",
    reason: (r: string) => r,
    typeAnswer: "Type your answer…",
    check: "Check",
    dontKnow: "I don't know",
    right: "Nice! ✅",
    wrong: "Not quite ❌",
    answerWas: "Answer",
    source: "From your notes",
    recallNow: "Recall now",
    mastery: "Mastery",
    next: "Next",
    results: "See results",
    doneTitle: (r: number, n: number) => `${r} / ${n} right`,
    doneGreat: "Great round! 🔥",
    doneOk: "Every wrong answer tells me what to bring back. That's how this works 💪",
    again: "Another round",
    toToday: "Back to Today",
    single: (name: string) => `Review: ${name}`,
    noneForTopic: "No quiz questions for this topic right now",
    noneForTopicBody: "Questions you got right in the last 30 minutes take a break. Reread the page, or try the whole quiz.",
    allTopics: "Quiz on everything",
    why: {
      review: (p: string) => `Showing this because there's a ${p} chance you've forgotten it (forgetting model)`,
      weak: (m: string) => `Your mastery here is ${m}, so it's a weak spot (knowledge tracing)`,
      new: (page: number) => `New topic, from p. ${page} of your notes`,
      practice: (m: string) => `Not mastered yet (${m}), so a bit more practice`,
      fresh: "Mastered, but memory fades: keeping it fresh",
    },
    nextReview: (day: string) => `🗓 I'll bring this back ${day}`,
    nextReviewFar: "🗓 I won't ask this again for a long while",
  },
  chat: {
    title: "Chat with your notes",
    all: "All notes",
    placeholder: "Ask your notes… (EN / 中文)",
    send: "Send",
    emptyTitle: "Ask me anything about your notes",
    emptyBody: "I answer from your PDFs and show the page I used.",
    noDocs: "Upload a lecture PDF first, then ask me about it.",
    suggest: (name: string) => `What is ${name}?`,
    thinking: "Reading your notes…",
    offline: "Quoting your notes directly (offline mode, no Claude key).",
    notInNotes: "Not found in your notes.",
    sources: "Sources",
    clear: "Clear chat",
    notStored: "Chats are not saved on the server.",
    supportTitle: "Let's pause the studying",
  },
  progress: {
    title: "Progress",
    score: "Weekly score",
    scoreSub: "out of 100",
    streak: "Streak",
    streakDays: (n: number) => `${n} day${n === 1 ? "" : "s"}`,
    accuracy: "Right this week",
    vsLast: (pp: number) => `${pp > 0 ? "▲" : pp < 0 ? "▼" : "■"} ${Math.abs(pp).toFixed(0)} pts vs last week`,
    noLast: "no data for last week",
    trend: {
      improving: "📈 Improving",
      steady: "➡️ Steady",
      plateau: "⏸️ Plateau",
      declining: "📉 Slipping",
      "not enough data": "🌱 Just getting started",
    } as Record<string, string>,
    trendHelp: {
      improving: "Your daily accuracy is going up (statistically, not just one good day).",
      steady: "No big change either way. Keep going.",
      plateau: "You keep studying but nothing moves. Time to switch methods.",
      declining: "Your daily accuracy is trending down. Shorter, more frequent sessions help.",
      "not enough data": "I need about 5 study days with 5+ answers each to spot a trend.",
    } as Record<string, string>,
    masteryTitle: "Mastery by topic",
    masteryLead: "How sure I am that you know each topic (Bayesian Knowledge Tracing). Weakest first.",
    mastered: "✓ mastered",
    row: (n: number, acc: string, recall: string) => `${n} answer${n === 1 ? "" : "s"} · ${acc} right · recall now ${recall}`,
    notStarted: (n: number) => `Not started yet: ${n} topic${n === 1 ? "" : "s"}`,
    nothing: "No answers yet. Do a quiz and your progress shows up here.",
    howScore: "How the score works: up to 50 points for mastery gained this week, 25 for study days (5 = full), 25 for accuracy vs last week.",
    howTitle: "How I know this 🧠",
    how: [
      "Mastery = how sure I am that you KNOW a topic. Bayesian Knowledge Tracing updates it after every answer: a right answer counts less if it could be a lucky guess.",
      "Recall = the chance you still REMEMBER it right now. A LightGBM forgetting model (trained on 12.9M Duolingo reviews) looks at how long ago you practised and how it went.",
      "A topic is due for review when recall drops below 90%. The model learned from language learners, not EECS students, so reviews tend to come in bunches. It gets retrained on our own answers in the beta.",
      "Your trend uses a Mann-Kendall test on daily accuracy: \"improving\" means the rise is unlikely to be luck.",
    ],
  },
  me: {
    title: "Me",
    signedInAs: (n: string) => `Signed in as ${n}`,
    signOut: "Sign out",
    notes: "My lecture notes",
    notesLead: "PDFs I can read. Only the text is kept, never the file.",
    course: "Course (optional, e.g. EE2210)",
    choose: "Choose a PDF",
    uploading: "Reading your PDF…",
    makingQuiz: "Writing quiz questions…",
    uploaded: (p: number, q: number) => `Done: ${p} pages, ${q} questions`,
    already: "You already uploaded this one.",
    docMeta: (p: number, q: number) => `${p} pages · ${q} questions`,
    noText: (pages: string) => `No text on page ${pages} (pictures or scans; I can't read those)`,
    deleteDoc: "Delete this PDF?",
    deleteDocBody: "Its text and questions go away. Your answers stay in your learning history.",
    noDocs: "No PDFs yet.",
    exam: "Next exam",
    examLead: "The coach plans around it (mock exams when it's close).",
    clearExam: "Clear",
    mood: "Mood tracking",
    moodLead:
      "Off by default. When on, I keep your check-ins and the mood I read from your chat (never the text itself) to suggest breaks and session lengths.",
    moodOn: "On",
    moodOff: "Off",
    deleteMood: "Delete my mood data",
    moodDeleted: (c: number, s: number) => `Deleted ${c} check-ins and ${s} mood readings. Tracking is off.`,
    theme: "Theme",
    themes: { system: "Auto", light: "Light", dark: "Dark" },
    language: "Language",
    langs: { auto: "Auto", en: "English", zh: "中文", mixed: "Mixed 中英" },
    langHelp: "Auto = I answer the way you write. Mixed = 中文 with English technical terms.",
    under: "Under the hood",
    deleteAccount: "Delete my account",
    deleteAccountBody: "Everything goes: answers, PDFs, mood data, settings, the account. This can't be undone.",
    deleteAccountYes: "Yes, delete everything",
    streak: (n: number) => `${n}-day streak`,
    password: "Change password",
    currentPassword: "Current password",
    newPassword: "New password (8+ characters)",
    passwordChanged: "Password changed ✓ Your other devices are signed out.",
    wrongPassword: "The current password is wrong.",
    feedback: "How's your buddy? 💬",
    feedbackLead: "This is a beta. Your answers decide what changes.",
    helpful: "Helpful?",
    annoying: "Annoying?",
    scale: ["not at all", "", "", "", "very"],
    tone: "The tone is…",
    tones: { too_casual: "too casual", just_right: "just right", too_formal: "too formal" },
    comment: "Anything else? (optional)",
    send: "Send",
    thanks: "Thanks! 🙏 Got it.",
    tellMe: "Tell me how I'm doing →",
  },
};

const zh: typeof en = {
  appName: "Stress Buddies",
  nav: { today: "今天", chat: "聊天", quiz: "測驗", progress: "進度", me: "我" },
  common: {
    retry: "再試一次",
    cancel: "取消",
    delete: "刪除",
    save: "儲存",
    saved: "已儲存 ✓",
    back: "返回",
    loading: "載入中…",
    page: (p: number) => `第 ${p} 頁`,
    minutes: (m: number) => `${m} 分鐘`,
  },
  errors: {
    network: "我的腦袋連不上 🧠🔌 API 沒有回應，它有在跑嗎？",
    notFound: "咦，找不到了，是不是被刪掉了？",
    tooBig: "這份 PDF 太大了（上限 30 MB），要不要拆開來？",
    notPdf: "目前我只看得懂 PDF 📄",
    badPdf: (d: string) => `這份 PDF 我讀不了：${d}`,
    signedOut: "登入過期了，重新登入就好。",
    forbidden: "這個不是你的喔 🙈",
    invalid: (d: string) => `這個請求怪怪的：${d}`,
    server: (code: number) => `糟糕，我這邊出錯了（錯誤 ${code}），再試一次？`,
    tooMany: "試太多次了，休息 15 分鐘再來 ☕",
    taken: "這個帳號名稱有人用了，換一個？",
    wrongLogin: "帳號或密碼不對 🤔",
    inviteNeeded: "這個 Stress Buddies 需要邀請碼，問問架設的人。",
  },
  page: {
    errorTitle: "糟糕，我的筆記掉滿地了 📚💥",
    errorBody: "這個畫面出錯了，不是你的問題，是我的。",
    notFoundTitle: "這一頁翹課了 🙈",
    notFoundBody: "找不到你要的頁面。",
    home: "回到今天",
  },
  auth: {
    signup: "註冊",
    login: "登入",
    username: "帳號名稱",
    usernameHelp: "3-32 個英文字母、數字、- 或 _",
    password: "密碼",
    passwordHelp: "至少 8 個字元",
    invite: "邀請碼",
    createAccount: "建立帳號",
    logIn: "登入",
    expired: "登入過期了，重新登入就好。",
    consent: "我同意我的作答紀錄（主題、對錯、時間）和收到的讀書建議用來改進這個課堂專案的模型。讀書夥伴有時會換個讀書方法試試，看哪種最有效。我隨時可以刪除所有資料（我 → 刪除我的帳號）。",
  },
  welcome: {
    hi: "嗨，我是你的讀書夥伴 👋",
    lead: "我會讀你的上課講義、幫你出題，並在考試前提醒你快忘掉的東西。",
    points: ["📄 上傳講義 PDF，用中文或英文問我都可以", "🎯 快速小測驗，快忘的先考", "📈 看看你真正掌握了哪些"],
    nameLabel: "要怎麼稱呼你？",
    namePh: "例如：Ryl",
    go: "開始吧",
    privacy: "聊天內容不會被儲存。心情追蹤預設關閉。",
  },
  today: {
    greet: { morning: "早安", afternoon: "午安", evening: "晚安", night: "還沒睡啊" },
    examIn: (d: number) => (d === 0 ? "今天考試，加油 💪" : d === 1 ? "明天考試！" : `還有 ${d} 天考試`),
    firstTitle: "先給我你的講義 📄",
    firstBody: "上傳一份講義 PDF，我會讀完、出題，並開始追蹤你記得多少。",
    firstCta: "上傳講義 PDF",
    planTitle: "現在的讀書計畫",
    why: "原因",
    start: (m: number) => `開始 ${m} 分鐘`,
    studyAnyway: "還是要讀",
    breakOk: "休息好了 ✓",
    focus: "重點",
    reviewsTitle: "今天要複習",
    reviewsLead: "你開始忘記的主題，最弱的排前面。",
    review: "複習",
    remember: (p: string) => `你還記得的機率 ${p}`,
    noAnswersYet: "還沒有要複習的。先做幾題測驗，我就會開始追蹤。",
    allCaughtUp: "都複習完了 ✨ 目前沒有快忘的。",
    soonTitle: "這週接下來",
    soonItem: (day: string) => `${day}複習`,
    laterToday: "今天稍晚",
    then: (x: string) => `然後${x}`,
    energy: ["沒電", "低", "普通", "不錯", "滿格"],
    stress: { 1: "😌 放鬆", 3: "😐 普通", 5: "😰 壓力大" },
    stressQ: "壓力？",
    changeCheckin: "修改",
    nudgeCta: "2 分鐘複習",
    reread: (page: number) => `📄 重讀第 ${page} 頁`,
    whyShown: "為什麼出現這個",
    winsTitle: "小成就",
    checkinPrivacy: "除非在「我」開啟心情追蹤，否則不會儲存。",
  },
  quiz: {
    title: "測驗",
    noDocs: "還沒有講義",
    noDocsBody: "上傳一份講義 PDF，我就幫你出題。",
    upload: "上傳 PDF",
    makeTitle: "我來幫你出題 ✍️",
    makeBody: (n: number) => `有 ${n} 份 PDF 還沒有題目。`,
    make: "幫我出題",
    making: "出題中…（用 Claude 可能要一分鐘）",
    madeNone: "這份 PDF 出不了題目，是不是大多是圖片？",
    noneLeft: "最近的題目你都答過了 🎉",
    noneLeftBody: "答對的題目休息一下才會再出現。去「今天」看看要複習什麼。",
    progress: (i: number, n: number) => `第 ${i} / ${n} 題`,
    whyThis: "為什麼考這題",
    reason: (r: string) => r,
    typeAnswer: "輸入你的答案…",
    check: "對答案",
    dontKnow: "我不知道",
    right: "答對了！✅",
    wrong: "差一點 ❌",
    answerWas: "答案",
    source: "出處",
    recallNow: "現在記得的機率",
    mastery: "掌握度",
    next: "下一題",
    results: "看結果",
    doneTitle: (r: number, n: number) => `答對 ${r} / ${n}`,
    doneGreat: "這輪很棒！🔥",
    doneOk: "答錯的題目會告訴我要再考什麼，這就是重點 💪",
    again: "再來一輪",
    toToday: "回到今天",
    single: (name: string) => `複習：${name}`,
    noneForTopic: "這個主題現在沒有題目",
    noneForTopicBody: "30 分鐘內答對的題目會先休息。可以重讀講義，或做全部的測驗。",
    allTopics: "全部一起測驗",
    why: {
      review: (p: string) => `出現這題是因為你有 ${p} 的機率已經忘記了（遺忘模型）`,
      weak: (m: string) => `你在這裡的掌握度是 ${m}，算是弱點（知識追蹤）`,
      new: (page: number) => `新主題，出自講義第 ${page} 頁`,
      practice: (m: string) => `還沒掌握（${m}），多練習一下`,
      fresh: "已經掌握了，但記憶會淡掉：複習保鮮一下",
    },
    nextReview: (day: string) => `🗓 我會在${day}再考你這題`,
    nextReviewFar: "🗓 這題很久以後才會再考",
  },
  chat: {
    title: "問你的講義",
    all: "全部講義",
    placeholder: "問問你的講義…",
    send: "送出",
    emptyTitle: "講義有什麼不懂都可以問我",
    emptyBody: "我會根據你的 PDF 回答，並標出用到的頁數。",
    noDocs: "先上傳一份講義 PDF，再來問我。",
    suggest: (name: string) => `${name} 是什麼？`,
    thinking: "正在翻你的講義…",
    offline: "直接引用你的講義（離線模式，沒有 Claude 金鑰）。",
    notInNotes: "講義裡找不到。",
    sources: "出處",
    clear: "清除對話",
    notStored: "對話不會存在伺服器上。",
    supportTitle: "先暫停讀書一下",
  },
  progress: {
    title: "進度",
    score: "本週分數",
    scoreSub: "滿分 100",
    streak: "連續天數",
    streakDays: (n: number) => `${n} 天`,
    accuracy: "本週答對率",
    vsLast: (pp: number) => `${pp > 0 ? "▲" : pp < 0 ? "▼" : "■"} 比上週 ${pp >= 0 ? "高" : "低"} ${Math.abs(pp).toFixed(0)} 個百分點`,
    noLast: "上週沒有資料",
    trend: {
      improving: "📈 進步中",
      steady: "➡️ 穩定",
      plateau: "⏸️ 停滯",
      declining: "📉 下滑",
      "not enough data": "🌱 剛開始",
    },
    trendHelp: {
      improving: "你每天的答對率在上升（有統計意義，不只是某天運氣好）。",
      steady: "沒有明顯變化，繼續保持。",
      plateau: "一直在讀但沒有進步，該換個讀書方法了。",
      declining: "每天的答對率在下降。短一點、多幾次的讀書時段會有幫助。",
      "not enough data": "我需要大約 5 天、每天至少 5 題的資料才看得出趨勢。",
    },
    masteryTitle: "各主題掌握度",
    masteryLead: "我多確定你會每個主題（貝氏知識追蹤 BKT）。最弱的排前面。",
    mastered: "✓ 已掌握",
    row: (n: number, acc: string, recall: string) => `${n} 題 · 答對 ${acc} · 現在記得 ${recall}`,
    notStarted: (n: number) => `還沒開始：${n} 個主題`,
    nothing: "還沒有作答紀錄。做一輪測驗，進度就會出現在這裡。",
    howScore: "分數怎麼算：本週掌握度提升最多 50 分、讀書天數 25 分（5 天滿分）、答對率比上週 25 分。",
    howTitle: "我怎麼知道的 🧠",
    how: [
      "掌握度＝我多確定你「會」這個主題。貝氏知識追蹤（BKT）每答一題就更新一次：可能是猜對的，就算少一點。",
      "記得的機率＝你現在還「記得」的機率。LightGBM 遺忘模型（用 1290 萬筆 Duolingo 複習資料訓練）看你多久前練過、練得怎麼樣。",
      "記得的機率低於 90% 就該複習。模型是從語言學習者學來的，不是電資學生，所以複習常常一次來好幾個。Beta 之後會用我們自己的作答資料重新訓練。",
      "趨勢用 Mann-Kendall 檢定看每天的答對率：「進步中」代表不太可能只是運氣好。",
    ],
  },
  me: {
    title: "我",
    signedInAs: (n: string) => `目前登入：${n}`,
    signOut: "登出",
    notes: "我的講義",
    notesLead: "我讀得到的 PDF。只保留文字，不保留檔案。",
    course: "課程（選填，例如 EE2210）",
    choose: "選擇 PDF",
    uploading: "正在讀你的 PDF…",
    makingQuiz: "正在出題…",
    uploaded: (p: number, q: number) => `完成：${p} 頁、${q} 題`,
    already: "這份你已經上傳過了。",
    docMeta: (p: number, q: number) => `${p} 頁 · ${q} 題`,
    noText: (pages: string) => `第 ${pages} 頁沒有文字（圖片或掃描檔，我讀不到）`,
    deleteDoc: "要刪除這份 PDF 嗎？",
    deleteDocBody: "它的文字和題目會被刪除，你的作答紀錄會保留。",
    noDocs: "還沒有 PDF。",
    exam: "下一次考試",
    examLead: "教練會依照考試時間安排（快考試時做模擬考）。",
    clearExam: "清除",
    mood: "心情追蹤",
    moodLead: "預設關閉。開啟後，我會保存你的打卡和從聊天讀出的心情（不保存文字），用來建議休息和讀書時間。",
    moodOn: "開",
    moodOff: "關",
    deleteMood: "刪除我的心情資料",
    moodDeleted: (c: number, s: number) => `已刪除 ${c} 筆打卡和 ${s} 筆心情紀錄，追蹤已關閉。`,
    theme: "外觀",
    themes: { system: "自動", light: "淺色", dark: "深色" },
    language: "語言",
    langs: { auto: "自動", en: "English", zh: "中文", mixed: "中英混合" },
    langHelp: "自動＝你怎麼寫，我就怎麼回。中英混合＝中文句子加英文專有名詞。",
    under: "幕後的模型",
    deleteAccount: "刪除我的帳號",
    deleteAccountBody: "所有資料都會刪除：作答紀錄、PDF、心情資料、設定和帳號，無法復原。",
    deleteAccountYes: "確定，全部刪除",
    streak: (n: number) => `連續 ${n} 天`,
    password: "修改密碼",
    currentPassword: "目前的密碼",
    newPassword: "新密碼（至少 8 個字元）",
    passwordChanged: "密碼已修改 ✓ 其他裝置都已登出。",
    wrongPassword: "目前的密碼不對。",
    feedback: "你的讀書夥伴表現如何？💬",
    feedbackLead: "這是 beta 版，你的回饋會決定要改什麼。",
    helpful: "有幫助嗎？",
    annoying: "會煩嗎？",
    scale: ["完全不會", "", "", "", "非常"],
    tone: "語氣…",
    tones: { too_casual: "太隨便", just_right: "剛剛好", too_formal: "太正式" },
    comment: "還有什麼想說的？（選填）",
    send: "送出",
    thanks: "謝謝！🙏 收到了。",
    tellMe: "告訴我我表現得怎麼樣 →",
  },
};

export type Dict = typeof en;
