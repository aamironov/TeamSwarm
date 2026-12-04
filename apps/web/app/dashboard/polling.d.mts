export type Visibility = { hidden(): boolean; subscribe(listener: () => void): () => void };
export type PollingController = { start(): void; restart(): void; pause(): void; dispose(): void };
export type PollingOptions = {
  interval?: number; maxBackoff?: number;
  timers?: { setTimeout(callback: () => void, delay: number): unknown; clearTimeout(timer: any): void };
  visibility?: Visibility; onError?(error: unknown): void; onSuccess?(): void;
};
export function browserVisibility(): Visibility;
export function createPollingController(options: PollingOptions & {
  refresh(signal: AbortSignal, current: () => boolean): Promise<boolean | void>;
}): PollingController;
export type RequestTicket = { current(): boolean; finish(): void; json<T>(url: string, options?: RequestInit): Promise<T> };
export function createRequestScope(fetcher?: typeof fetch): { invalidate(): void; ticket(): RequestTicket };
type TaskState = { id: string; status: string; workflow_revision?: number; queue_status?: string | null; worker_id?: string | null };
type RunState = { id: string; status: string; tasks: TaskState[] };
export type Progress<U> = { id: string; status: string; created_at: string; updated_at: string; tasks: TaskState[]; usage: U };
export function mergeRunProgress<R extends RunState, U>(run: R, progress: Progress<U>): R;
export function createRunPollingController<R extends RunState, U, T>(options: PollingOptions & {
  initialRun: R; apiBase: string; fetcher?: typeof fetch; now?(): number;
  onRun(run: R): void; onUsage(usage: U): void; onTrace(trace: T): void;
}): Omit<PollingController, 'restart'> & { restart(nextRun?: R): void };
type Message = { id: string; created_at: string };
type ChatPage = { id: string; messages: Message[]; has_more: boolean; next_before: string | null };
export function mergeMessages<M extends Message>(loaded: M[], incoming: M[]): M[];
export function mergeChatPage<C extends ChatPage>(loaded: C | null, incoming: C, older?: boolean): C;
