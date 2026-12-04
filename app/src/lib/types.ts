// Shapes of the FastAPI responses (api/schemas.py). Dates arrive as ISO strings.

export type AnswerOut = {
  event_id: number;
  user_id: string;
  concept_id: string;
  correct: boolean;
  timestamp: string;
  p_recall_now: number;
  mastery: number;
  next_review_at: string;
};

export type ReviewItem = {
  concept_id: string;
  p_recall_now: number;
  next_review_at: string;
  due: boolean;
  n_answers: number;
  last_review: string;
};

export type NextReviewsOut = { user_id: string; at: string; threshold: number; items: ReviewItem[] };

export type MasteryItem = {
  concept_id: string;
  mastery: number;
  mastered: boolean;
  n_answers: number;
  accuracy: number;
  params: string;
  start: number | null;
};

export type MasteryOut = { user_id: string; items: MasteryItem[] };

export type SettingsOut = {
  user_id: string;
  mood_tracking: boolean;
  timezone: string;
  exam_date: string | null;
};

export type SettingsIn = {
  user_id: string;
  mood_tracking?: boolean;
  timezone?: string;
  exam_date?: string | null;
  clear_exam_date?: boolean;
};

export type CheckinOut = {
  id: number;
  user_id: string;
  timestamp: string;
  energy: number;
  stress: number;
  state: string;
};

export type Contact = { name: string; detail: string; phone: string | null; url: string | null };

export type Support = {
  stop_study_tips: boolean;
  message: string;
  message_other_language: string;
  contacts: Contact[];
};

export type MoodOut = {
  user_id: string;
  at: string;
  tracking: boolean;
  reading: {
    state: string;
    confidence: number;
    source: string;
    reasons: string[];
    energy?: number | null;
    stress?: number | null;
  } | null;
  behaviour: { state: string | null; reasons: string[] } | null;
};

export type Progress = {
  week: {
    answers: number;
    accuracy: number | null;
    study_days: number;
    mastery_gain: number;
    concepts_improved: number;
  };
  last_week: { answers: number; accuracy: number | null; study_days: number };
  accuracy_change_pp: number | null;
  accuracy_change_pct: number | null;
  streak_days: number;
  trend: { label: string; tau: number | null; p_value: number | null; days_used: number };
  score: number;
  headline: string;
};

export type ProgressOut = { user_id: string; at: string; progress: Progress };

export type Recommendation = {
  rule: number;
  kind: "study" | "break" | "support";
  method: string | null;
  method_name: string | null;
  minutes: number | null;
  break_type: string | null;
  then: string | null;
  focus: string[];
  message: string;
  reasons: string[];
  support?: Support;
  /** Phase 4c: "rules", or the method was swapped by "explore" / the learned "bandit" */
  policy?: "rules" | "explore" | "bandit";
  rule_method?: string | null;
  log_id?: number | null;
};

export type CoachOut = {
  user_id: string;
  at: string;
  recommendation: Recommendation;
  inputs: {
    mood: string;
    mood_tracking: boolean;
    trend: string;
    days_until_exam: number | null;
    local_hour: number;
    fading_concepts: number;
    progress_headline: string;
  };
};

export type DocumentOut = {
  id: number;
  user_id: string;
  course: string;
  title: string;
  filename: string;
  n_pages: number;
  n_chunks: number;
  pages_without_text: number[];
  languages: Record<string, number>;
  warnings: string[];
  embedder: string;
  created_at: string;
  created: boolean;
  n_questions: number;
};

export type DocumentListOut = { user_id: string; items: DocumentOut[] };

export type Citation = { n: number; document_id: number; document_title: string; page: number; quote: string };

export type ChatTurn = { role: "user" | "assistant"; content: string };

export type ChatOut = {
  user_id: string;
  answer: string;
  citations: Citation[];
  grounded: boolean;
  in_notes: boolean;
  mode: "claude" | "offline" | "support";
  language: "en" | "zh" | "mixed";
  note: string | null;
  support: Support | null;
  mood_state: string | null;
  retrieved: { document_id: number; page: number; similarity: number }[];
};

export type QuizGenOut = {
  document_id: number;
  mode: string;
  note: string | null;
  concepts: { concept_id: string; name: string; pages: number[] }[];
  n_questions: number;
  n_rejected: number;
  rejected_reasons: Record<string, number>;
};

export type QuizItem = {
  question_id: number;
  document_id: number;
  document_title: string;
  page: number;
  concept_id: string;
  concept_name: string;
  kind: "mcq" | "short";
  question: string;
  options: string[];
  reason: string;
  reason_kind: "review" | "weak" | "new" | "practice" | "fresh";
  p_recall: number | null;
  mastery: number | null;
};

export type QuizOut = { user_id: string; at: string; items: QuizItem[] };

export type QuizAnswerOut = {
  question_id: number;
  correct: boolean;
  graded_by: string;
  feedback: string;
  correct_answer: string;
  answer_index: number | null;
  explanation: string;
  citation: { document_id: number; document_title: string; page: number };
  logged: AnswerOut;
  buddy: { kind: string; message: string } | null;
};

export type ConceptCatalogItem = {
  concept_id: string;
  name: string;
  course: string;
  documents: { document_id: number; document_title: string; pages: number[] }[];
  n_questions: number;
};

export type ConceptCatalogOut = { user_id: string; items: ConceptCatalogItem[] };

export type Health = {
  status: string;
  version: string;
  database: string;
  recall_threshold: number;
  models: Record<string, string>;
  auth: { required: boolean; invite_code: boolean };
};

// ---------------------------------------------------------------- Phase 3 (M10): accounts
export type FeedbackIn = {
  helpful?: number;
  annoying?: number;
  tone?: "too_casual" | "just_right" | "too_formal";
  comment?: string;
  lang?: string;
};

export type AuthOut = { token: string; user_id: string; name: string; expires_at: string };

// ---------------------------------------------------------------- Phase 3 (M9): the buddy
export type BuddyLang = "en" | "zh" | "mixed";

export type Nudge = {
  concept_id: string;
  name: string;
  message: string;
  why: string; // "62% chance you'll forget it by Friday"
  p_recall_now: number;
  p_forget_by: number;
  by: string;
  by_label: string;
  by_exam: boolean;
};

export type Win = { kind: string; message: string; concept_id: string | null; at: string | null; n: number | null };

export type Session = { kind: "quick" | "full" | "break" | "support"; minutes: number | null; questions: number; label: string };

export type BuddyHome = {
  user_id: string;
  at: string;
  lang: BuddyLang;
  greeting: string;
  headline: string;
  checkin: { prompt: string; done_today: boolean | null; reply: string | null; stored: boolean };
  plan: Recommendation & { focus_names: string[]; session: Session };
  nudges: Nudge[];
  wins: Win[];
  streak_days: number;
  exam: { date: string | null; days: number | null };
  inputs: CoachOut["inputs"];
};
