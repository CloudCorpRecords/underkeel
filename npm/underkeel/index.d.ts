export interface ToolCall {
  id: string;
  type: "function";
  index?: number;
  function: {
    name: string;
    arguments: string;
  };
}

export interface ToolDefinition {
  type: "function";
  function: {
    name: string;
    description?: string;
    parameters?: Record<string, unknown>;
  };
}

export interface ResponseFormat {
  type: "text" | "json_object" | "json_schema";
  json_schema?: {
    name?: string;
    schema: Record<string, unknown>;
  };
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
}

export interface StartOptions {
  model?: string;
  host?: string;
  port?: number;
  ctx?: number;
  kv?: "f32" | "f16" | "q8_0";
  kvF16?: boolean;
  compact?: boolean;
  ngram?: number;
  timeoutMs?: number;
}

export interface ChatOptions {
  model?: string;
  messages: ChatMessage[];
  temperature?: number;
  topP?: number;
  topK?: number;
  maxTokens?: number;
  thinking?: boolean;
  stop?: string | string[];
  tools?: ToolDefinition[];
  toolChoice?: "auto" | "none";
  responseFormat?: ResponseFormat;
  autoCompact?: boolean;
}

export interface ChatUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prefix_cache_hits?: number;
  compacted?: boolean;
  kv_shifts?: number;
  prefill_ms?: number;
  decode_ms?: number;
  tokens_per_second?: number;
}

export interface ChatCompletionResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: ChatMessage;
    finish_reason: string;
  }>;
  usage: ChatUsage;
}

export interface ChatStreamChunk {
  content: string;
  toolCalls: ToolCall[] | null;
  finishReason: string | null;
  usage: ChatUsage | null;
  raw: unknown;
}

export function resolveBinary(): string;

export class Underkeel {
  baseUrl: string;
  constructor(opts?: { baseUrl?: string });
  static start(opts?: StartOptions): Promise<Underkeel>;
  static list(): string;
  static pull(model: string): void;
  stop(): void;
  health(): Promise<{ status: string; engine: string; version: string; loaded_model: string | null }>;
  models(): Promise<{ object: "list"; data: Array<{ id: string; size_bytes: number }> }>;
  chat(opts: ChatOptions): Promise<ChatCompletionResponse>;
  chatStream(opts: ChatOptions): AsyncGenerator<ChatStreamChunk, void, unknown>;
  generate(opts: { model?: string; prompt: string; temperature?: number; maxTokens?: number; stop?: string | string[] }): Promise<unknown>;
}

export default Underkeel;
