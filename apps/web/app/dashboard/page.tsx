"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

import { browserVisibility, createPollingController, createRequestScope, createRunPollingController, mergeChatPage } from "./polling.mjs";
import type { RequestTicket } from "./polling.mjs";

type Task = {
  id: string;
  objective: string;
  workflow_revision?: number;
  dependencies: string[];
  model_profile: string;
  status: string;
  queue_status?: string | null;
  worker_id?: string | null;
  output?: string | null;
  error?: string | null;
};
type Run = {
  id: string;
  objective: string;
  status: string;
  final_output?: string | null;
  error?: string | null;
  tasks: Task[];
};
type Usage = {
  consumed_tokens: number;
  token_limit: number;
  consumed_cost_usd: number;
  cost_limit_usd: number;
};
type Model = {
  id: string;
  provider: string;
  location: "local" | "remote";
  availability: "available" | "configured" | "not_installed";
  profiles: string[];
};
type ModelCatalog = { active_provider: string; models: Model[] };
type Skill = { name: string; description: string; content_hash: string; allowed_tools: string[] };
type TokenUsageWindow = {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  by_model: Array<{ model: string; total_tokens: number }>;
};
type TraceEvent = { kind: string; message: string; task_id?: string | null; metadata: Record<string, string | number | boolean> };
type Trace = {
  events: TraceEvent[];
  workflow_revisions: Array<{ revision: number; status: string; reason: string; workflow_type: string }>;
  tool_calls: Array<{ task_id: string; tool_name: string; status: string; approval_state: string; rollback_status: string; result_excerpt: string }>;
  approvals: Array<{ workflow_revision: number; decision: string; comment: string }>;
};
type TraceSummary = { run_id: string; total_events: number; truncated: boolean; events: Array<{ id: string; timestamp: string; kind: string; message: string }> };
type Project = { id: string; name: string; directory: string };
type ChatMessage = { created_at: string; id: string; role: "user" | "assistant"; content: string; model?: string | null; context_hash?: string | null };
type Chat = { id: string; project_id: string; title: string; messages: ChatMessage[]; has_more: boolean; next_before: string | null };
type PromptAttachment = { filename: string; content: string };

const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export default function Dashboard() {
  const [objective, setObjective] = useState("");
  const [run, setRun] = useState<Run | null>(null);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [skills, setSkills] = useState<Skill[]>([]);
  const [selectedSkills, setSelectedSkills] = useState<string[]>([]);
  const [plannerBackend, setPlannerBackend] = useState<"deterministic" | "provider-agent" | "autogen">("deterministic");
  type Workflow = "standard" | "delivery_cycle" | "review_repair" | "conditional" | "map_reduce" | "refinement" | "human_approval";
  const [workflow, setWorkflow] = useState<Workflow>("delivery_cycle");
  const [approveWriteTools, setApproveWriteTools] = useState(false);
  const [conditionValue, setConditionValue] = useState(true);
  const [trueBranch, setTrueBranch] = useState("Execute the true branch.");
  const [falseBranch, setFalseBranch] = useState("Execute the false branch.");
  const [mapItems, setMapItems] = useState("partition one\npartition two");
  const [usage24h, setUsage24h] = useState<TokenUsageWindow | null>(null);
  const [trace, setTrace] = useState<Trace | null>(null);
  const [traceSummary, setTraceSummary] = useState<TraceSummary | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [olderLoading, setOlderLoading] = useState(false);
  const [requests] = useState(() => ({ projects: createRequestScope(), project: createRequestScope(), chat: createRequestScope(), run: createRequestScope(), createProject: createRequestScope() }));
  const runPolling = useRef<ReturnType<typeof createRunPollingController<Run, Usage, TraceSummary>> | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectDirectory, setProjectDirectory] = useState("");
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [chats, setChats] = useState<Chat[]>([]);
  const [selectedChat, setSelectedChat] = useState<Chat | null>(null);
  const [chatPrompt, setChatPrompt] = useState("");
  const [chatAttachments, setChatAttachments] = useState<PromptAttachment[]>([]);
  const [runAttachments, setRunAttachments] = useState<PromptAttachment[]>([]);
  const [chatSending, setChatSending] = useState(false);
  const [chatError, setChatError] = useState("");
  const [error, setError] = useState("");
  const [catalogRefreshError, setCatalogRefreshError] = useState("");
  const [runRefreshError, setRunRefreshError] = useState("");
  const isActive = run?.status === "pending" || run?.status === "running";

  async function readAttachments(files: FileList | null): Promise<PromptAttachment[]> {
    if (!files) return [];
    return Promise.all(Array.from(files).map(async (file) => ({ filename: file.name, content: await file.text() })));
  }

  // All selection requests use tickets so cleanup covers fetch and JSON decoding.
  async function request(scope: ReturnType<typeof createRequestScope>, action: (ticket: RequestTicket) => Promise<void>, report = setError) {
    const ticket = scope.ticket();
    try { await action(ticket); }
    catch (cause) { if (ticket.current()) report(cause instanceof Error ? cause.message : "Request failed."); }
    finally { ticket.finish(); }
  }

  useEffect(() => {
    const visibility = browserVisibility();
    let skillsLoaded = false;
    const dashboard = createPollingController({ interval: 30_000, visibility,
      async refresh(signal, current) {
        const read = async (path: string) => {
          const response = await fetch(`${apiBase}${path}`, { signal, cache: "no-store" });
          const body = await response.json();
          if (!response.ok) throw new Error("Unable to refresh the dashboard.");
          return body;
        };
        const results = await Promise.allSettled([
          read("/models"), read("/usage/last-24-hours"),
          ...(skillsLoaded ? [] : [read("/skills")]),
        ]);
        if (!current()) return;
        const [models, totals] = results;
        if (models.status === "fulfilled") setCatalog(models.value);
        if (totals.status === "fulfilled") setUsage24h(totals.value);
        if (results[2]?.status === "fulfilled") { setSkills(results[2].value); skillsLoaded = true; }
        if (results.some((result) => result.status === "rejected")) throw new Error("Dashboard refresh failed.");
      },
      onError: () => setCatalogRefreshError("Dashboard refresh failed; retrying."),
      onSuccess: () => setCatalogRefreshError(""),
    });
    dashboard.start();
    void request(requests.projects, async (ticket) => {
      const next = await ticket.json<Project[]>(`${apiBase}/projects`);
      if (ticket.current()) setProjects((current) => [...current, ...next.filter((project) => !current.some((item) => item.id === project.id))]);
    });
    return () => {
      dashboard.dispose();
      for (const scope of Object.values(requests)) scope.invalidate();
    };
  }, [requests]);

  function changeProject(projectId: string) {
    if (projectId === selectedProjectId) return;
    requests.project.invalidate();
    requests.chat.invalidate();
    requests.createProject.invalidate();
    requests.run.invalidate();
    runPolling.current?.dispose();
    setSelectedProjectId(projectId);
    setChats([]);
    setSelectedChat(null);
    setChatSending(false);
    setOlderLoading(false);
    setChatAttachments([]);
    setRun(null);
    setTrace(null);
    setTraceSummary(null);
    setUsage(null);
    setTraceLoading(false);
  }

  useEffect(() => {
    requests.project.invalidate();
    if (selectedProjectId) void request(requests.project, async (ticket) => {
      const next = await ticket.json<Chat[]>(`${apiBase}/projects/${selectedProjectId}/chats`);
      if (!ticket.current()) return;
      setChats((current) => [...current, ...next.filter((chat) => !current.some((item) => item.id === chat.id))]);
    }, setChatError);
    return () => requests.project.invalidate();
  }, [selectedProjectId, requests]);

  useEffect(() => {
    setRunRefreshError("");
    if (!run) return;
    const controller = createRunPollingController<Run, Usage, TraceSummary>({
      initialRun: run, apiBase, visibility: browserVisibility(),
      onRun: setRun, onUsage: setUsage, onTrace: setTraceSummary,
      onError: () => setRunRefreshError("Run refresh failed; retrying."),
      onSuccess: () => setRunRefreshError(""),
    });
    runPolling.current = controller;
    controller.start();
    return () => { controller.dispose(); if (runPolling.current === controller) runPolling.current = null; };
    // Status changes belong to the controller, including approval restarts.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.id]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    requests.run.invalidate();
    runPolling.current?.dispose();
    setRun(null);
    setTrace(null);
    setTraceSummary(null);
    setTraceLoading(false);
    setError("");
    setUsage(null);
    await request(requests.run, async (ticket) => {
      const nextRun = await ticket.json<Run>(`${apiBase}/runs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          objective,
          attachments: runAttachments,
          workflow,
          max_cycles: 2,
          skills: selectedSkills,
          planner_backend: plannerBackend,
          workspace_root: projects.find((project) => project.id === selectedProjectId)?.directory,
          approve_write_tools: approveWriteTools,
          conditional: workflow === "conditional" ? {
            condition: conditionValue,
            if_true: trueBranch,
            if_false: falseBranch,
          } : undefined,
          map_reduce: workflow === "map_reduce" ? {
            items: mapItems.split("\n").map((item) => item.trim()).filter(Boolean),
          } : undefined,
        }),
      });
      if (!ticket.current()) return;
      setRun(nextRun);
      setRunAttachments([]);
    });
  }

  async function decideApproval(decision: "approve" | "reject") {
    if (!run) return;
    setError("");
    await request(requests.run, async (ticket) => {
      const nextRun = await ticket.json<Run>(`${apiBase}/runs/${run.id}/approval`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, comment: `${decision} from dashboard` }),
      });
      if (!ticket.current()) return;
      setRun(nextRun);
      runPolling.current?.restart(nextRun);
    });
  }

  async function loadFullTrace() {
    if (!run || traceLoading) return;
    setTraceLoading(true);
    await request(requests.run, async (ticket) => {
      try {
        const next = await ticket.json<Trace>(`${apiBase}/runs/${run.id}/trace`);
        if (ticket.current()) setTrace(next);
      }
      finally { if (ticket.current()) setTraceLoading(false); }
    });
  }

  async function createProject(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    requests.createProject.invalidate();
    setChatError("");
    await request(requests.createProject, async (ticket) => {
      const project = await ticket.json<Project>(`${apiBase}/projects`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ directory: projectDirectory }),
      });
      if (!ticket.current()) return;
      setProjects((current) => [...current.filter((item) => item.id !== project.id), project]);
      setProjectDirectory("");
      changeProject(project.id);
    }, setChatError);
  }

  function chooseChat(chat: Chat | null) {
    requests.chat.invalidate();
    setSelectedChat(chat);
    setChatAttachments([]);
    setChatSending(false);
    setOlderLoading(false);
    setChatError("");
  }

  async function createChat() {
    if (!selectedProjectId) return;
    chooseChat(null);
    await request(requests.chat, async (ticket) => {
      const chat = await ticket.json<Chat>(`${apiBase}/chats`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id: selectedProjectId, title: "Project chat" }),
      });
      if (!ticket.current()) return;
      // The creation response is an empty full history, with no older page.
      setChats((current) => [chat, ...current]);
      setSelectedChat({ ...chat, has_more: false, next_before: null });
    }, setChatError);
  }

  async function selectChat(chatId: string) {
    chooseChat(null);
    await request(requests.chat, async (ticket) => {
      const next = await ticket.json<Chat>(`${apiBase}/chats/${chatId}?message_limit=50`);
      if (ticket.current()) setSelectedChat(next);
    }, setChatError);
  }

  async function loadOlderMessages() {
    if (!selectedChat?.next_before || olderLoading || chatSending) return;
    const chat = selectedChat;
    setOlderLoading(true);
    await request(requests.chat, async (ticket) => {
      try {
        const page = await ticket.json<Chat>(`${apiBase}/chats/${chat.id}?message_limit=50&before=${encodeURIComponent(chat.next_before!)}`);
        if (!ticket.current()) return;
        setSelectedChat((current) => current?.id === page.id ? mergeChatPage(current, page, true) : current);
      } finally { if (ticket.current()) setOlderLoading(false); }
    }, setChatError);
  }

  async function sendChat(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedChat || chatSending || olderLoading || (!chatPrompt.trim() && !chatAttachments.length)) return;
    setChatSending(true);
    setChatError("");
    await request(requests.chat, async (ticket) => {
      try {
        const chat = await ticket.json<Chat>(`${apiBase}/chats/${selectedChat.id}/messages?message_limit=50`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: chatPrompt || "Please review the attached files.", model_profile: "fast", attachments: chatAttachments }),
        });
        if (!ticket.current()) return;
        setSelectedChat((current) => current?.id === chat.id ? mergeChatPage(current, chat) : current);
        setChats((current) => current.map((item) => item.id === chat.id ? { ...item, title: chat.title } : item));
        setChatPrompt("");
        setChatAttachments([]);
      } finally { if (ticket.current()) setChatSending(false); }
    }, setChatError);
  }

  async function attachFiles(files: FileList | null, target: "chat" | "run") {
    const ticket = requests[target].ticket();
    try {
      const attachments = await readAttachments(files);
      if (ticket.current()) (target === "chat" ? setChatAttachments : setRunAttachments)(attachments);
    } catch (cause) { if (ticket.current()) (target === "chat" ? setChatError : setError)(cause instanceof Error ? cause.message : "Unable to read files."); }
    finally { ticket.finish(); }
  }

  return (
    <main>
      <section className="hero">
        <p className="eyebrow">TEAMSWARM / MVP</p>
        <h1>Coordinate a small team of AI agents.</h1>
        <p className="lede">The lead agent plans, routes, meters, consolidates, and validates each run.</p>
      </section>

      <section className="dashboard-grid" aria-label="Model and token dashboard">
        <section className="panel dashboard-panel">
          <div className="panel-heading">
            <div><p className="eyebrow">MODEL REGISTRY</p><h2>Available models</h2></div>
            {catalog && <span className="active-provider">active: {catalog.active_provider}</span>}
          </div>
          {catalog ? (
            <div className="model-list">
              {catalog.models.map((model) => (
                <article className="model-row" key={`${model.provider}-${model.id}`}>
                  <div><strong>{model.id}</strong><span>{model.provider}</span></div>
                  <div className="model-tags">
                    <span className={`badge ${model.location}`}>{model.location}</span>
                    <span className={`badge ${model.availability}`}>{model.availability.replace("_", " ")}</span>
                    {model.profiles.map((profile) => <span className="profile" key={profile}>{profile}</span>)}
                  </div>
                </article>
              ))}
            </div>
          ) : <p className="muted">Loading registered models…</p>}
        </section>

        <section className="panel dashboard-panel usage-window">
          <p className="eyebrow">ROLLING WINDOW</p>
          <h2>Tokens in the last 24 hours</h2>
          {usage24h ? (
            <>
              <strong className="token-total">{usage24h.total_tokens.toLocaleString()}</strong>
              <p className="muted">{usage24h.input_tokens.toLocaleString()} input · {usage24h.output_tokens.toLocaleString()} output</p>
              <div className="usage-by-model">
                {usage24h.by_model.length ? usage24h.by_model.map((item) => (
                  <div key={item.model}><span>{item.model}</span><strong>{item.total_tokens.toLocaleString()}</strong></div>
                )) : <p className="muted">No model calls have been recorded yet.</p>}
              </div>
            </>
          ) : <p className="muted">Loading token usage…</p>}
        </section>
      </section>

      <section className="panel chat-panel" aria-label="Project chat">
        <div className="panel-heading"><div><p className="eyebrow">PROJECT CHAT</p><h2>Persistent project conversations</h2></div></div>
        <form className="project-form" onSubmit={createProject}>
          <label htmlFor="project-directory">Project directory</label>
          <div><input id="project-directory" value={projectDirectory} onChange={(event) => setProjectDirectory(event.target.value)} placeholder="/absolute/path/to/project" required /><button>Add project</button></div>
        </form>
        <div className="chat-layout">
          <aside className="chat-sidebar">
            <label htmlFor="project-select">Project context</label>
            <select id="project-select" value={selectedProjectId} onChange={(event) => changeProject(event.target.value)}>
              <option value="">Select a project…</option>
              {projects.map((project) => <option key={project.id} value={project.id}>{project.name}</option>)}
            </select>
            <button className="secondary" type="button" disabled={!selectedProjectId} onClick={() => void createChat()}>New chat</button>
            <div className="chat-list">
              {chats.map((chat) => <button className={`chat-list-item ${selectedChat?.id === chat.id ? "selected" : ""}`} key={chat.id} type="button" onClick={() => void selectChat(chat.id)}>{chat.title}</button>)}
            </div>
          </aside>
          <div className="conversation">
            {selectedChat ? <>
              {selectedChat.has_more && <button className="secondary" type="button" disabled={olderLoading || chatSending} onClick={() => void loadOlderMessages()}>{olderLoading ? "Loading…" : "Load older messages"}</button>}
              <div className="messages">
                {selectedChat.messages.length ? selectedChat.messages.map((message) => <article className={`message ${message.role}`} key={message.id}><span>{message.role === "assistant" ? message.model ?? "assistant" : "you"}</span><p>{message.content}</p></article>) : <p className="muted">Start a conversation. The selected project directory is supplied as bounded context.</p>}
              </div>
              <form onSubmit={sendChat}>
                <label htmlFor="chat-prompt">Message</label>
                <textarea id="chat-prompt" value={chatPrompt} onChange={(event) => setChatPrompt(event.target.value)} placeholder="Ask about this project…" minLength={1} />
                <label htmlFor="chat-files">Attach text or source files</label>
                <input id="chat-files" type="file" multiple accept=".txt,.md,.py,.ts,.tsx,.js,.jsx,.json,.yaml,.yml,.toml,.csv,.html,.css,.sql,.xml,.log" onChange={(event) => void attachFiles(event.target.files, "chat")} />
                {chatAttachments.length > 0 && <p className="muted">Attached: {chatAttachments.map((item) => item.filename).join(", ")}</p>}
                <button disabled={chatSending || olderLoading || (!chatPrompt.trim() && !chatAttachments.length)}>{chatSending ? "Thinking…" : "Send message"}</button>
              </form>
            </> : <p className="muted">Add a project directory, select it, then create a chat. Chat history is persisted with that project.</p>}
          </div>
        </div>
        {chatError && <p className="error">{chatError}</p>}
      </section>

      <section className="panel">
        <form onSubmit={submit}>
          <label htmlFor="objective">Objective</label>
          <textarea id="objective" value={objective} onChange={(event) => setObjective(event.target.value)} placeholder="Describe the work to perform…" minLength={3} required />
          <label htmlFor="run-files">Attach text or source files</label>
          <input id="run-files" type="file" multiple accept=".txt,.md,.py,.ts,.tsx,.js,.jsx,.json,.yaml,.yml,.toml,.csv,.html,.css,.sql,.xml,.log" onChange={(event) => void attachFiles(event.target.files, "run")} />
          {runAttachments.length > 0 && <p className="muted">Attached: {runAttachments.map((item) => item.filename).join(", ")}</p>}
          <label htmlFor="workflow">Workflow</label>
          <select id="workflow" value={workflow} onChange={(event) => {
            const next = event.target.value as Workflow;
            setWorkflow(next);
            if (next !== "standard") setPlannerBackend("deterministic");
          }}>
            <option value="delivery_cycle">Delivery cycle</option>
            <option value="review_repair">Review / repair loop</option>
            <option value="conditional">Conditional branch</option>
            <option value="map_reduce">Map / reduce</option>
            <option value="refinement">Bounded refinement</option>
            <option value="human_approval">Human approval gate</option>
            <option value="standard">Generated task graph</option>
          </select>
          {workflow === "conditional" && <div className="workflow-config">
            <label>
              Condition value
              <select value={conditionValue ? "true" : "false"} onChange={(event) => setConditionValue(event.target.value === "true")}>
                <option value="true">True</option>
                <option value="false">False</option>
              </select>
            </label>
            <label>True branch<input value={trueBranch} onChange={(event) => setTrueBranch(event.target.value)} /></label>
            <label>False branch<input value={falseBranch} onChange={(event) => setFalseBranch(event.target.value)} /></label>
          </div>}
          {workflow === "map_reduce" && <label>
            Map partitions, one per line
            <textarea value={mapItems} onChange={(event) => setMapItems(event.target.value)} />
          </label>}
          <label htmlFor="planner-backend">Task planner</label>
          <select id="planner-backend" value={plannerBackend} onChange={(event) => {
            const next = event.target.value as "deterministic" | "provider-agent" | "autogen";
            setPlannerBackend(next);
            if (next !== "deterministic") setWorkflow("standard");
          }}>
            <option value="deterministic">Deterministic</option>
            <option value="provider-agent">TeamSwarm planning agent</option>
            <option value="autogen">Microsoft AutoGen planning agent</option>
          </select>
          {skills.length > 0 && <>
            <span className="form-label">Skills</span>
            <div className="skill-picker">
              {skills.map((skill) => <label key={skill.name}>
                <input
                  type="checkbox"
                  checked={selectedSkills.includes(skill.name)}
                  onChange={(event) => setSelectedSkills((current) => event.target.checked
                    ? [...current, skill.name]
                    : current.filter((name) => name !== skill.name))}
                />
                <span><strong>{skill.name}</strong><small>{skill.description}</small></span>
              </label>)}
            </div>
          </>}
          <label className="approval-toggle">
            <input
              type="checkbox"
              checked={approveWriteTools}
              onChange={(event) => setApproveWriteTools(event.target.checked)}
            />
            <span>Approve workspace write tools for this run</span>
          </label>
          <p className="muted">Tools are restricted to the selected project directory and every call is recorded. Select the workspace-coding skill to advertise those tools.</p>
          <button disabled={!objective.trim() || isActive}>{isActive ? "Running…" : "Start run"}</button>
        </form>
        {error && <p className="error">{error}</p>}
        {catalogRefreshError && <p className="error">{catalogRefreshError}</p>}
        {runRefreshError && <p className="error">{runRefreshError}</p>}
      </section>
      {run && (
        <section className="panel result">
          <div className="run-header"><span>Run {run.id.slice(0, 8)}</span><strong data-status={run.status}>{run.status}</strong></div>
          {run.status === "waiting_approval" && <div className="approval-actions">
            <p>This run is paused. Review the proposal and tool scope before deciding.</p>
            <button type="button" onClick={() => void decideApproval("approve")}>Approve and resume</button>
            <button className="danger" type="button" onClick={() => void decideApproval("reject")}>Reject</button>
          </div>}
          <h2>Task graph</h2>
          <div className="task-graph">
            {run.tasks.map((task, index) => {
              const dependencyLabels = task.dependencies.map((dependencyId) => run.tasks.find((candidate) => candidate.id === dependencyId)?.objective ?? dependencyId.slice(0, 8));
              return <article className="graph-node" key={`graph-${task.id}`}><span>Task {index + 1}</span><strong>{task.objective}</strong><p>{dependencyLabels.length ? `← depends on ${dependencyLabels.join(" · ")}` : "Entry task"}</p></article>;
            })}
          </div>
          <h2>Tasks</h2>
          <div className="tasks">
            {run.tasks.map((task) => <article key={task.id}><div><span>{task.model_profile}</span><strong>{task.status}</strong></div><p>{task.objective}</p>{task.dependencies.length > 0 && <p className="dependency">Depends on: {task.dependencies.map((id) => id.slice(0, 8)).join(", ")}</p>}{task.queue_status && <p className="queue-state">Queue: <strong>{task.queue_status}</strong>{task.worker_id && <> · Worker: {task.worker_id}</>}</p>}{task.output && <pre>{task.output}</pre>}{task.error && <p className="error">{task.error}</p>}</article>)}
          </div>
          {usage && <p className="usage">Tokens: {usage.consumed_tokens.toLocaleString()} / {usage.token_limit.toLocaleString()} · Estimated cost: ${usage.consumed_cost_usd.toFixed(4)} / ${usage.cost_limit_usd.toFixed(2)}</p>}
          {run.final_output && <><h2>Consolidated result</h2><pre className="final">{run.final_output}</pre></>}
          {traceSummary && <><h2>Decision timeline</h2><p className="muted">{traceSummary.truncated ? `Showing the latest ${traceSummary.events.length} relevant events (${traceSummary.total_events} total events).` : `${traceSummary.total_events} total events.`}</p><div className="timeline">{traceSummary.events.map((event) => <p key={event.id}><strong>{event.kind.replaceAll("_", " ")}</strong> {event.message}</p>)}</div></>}
          <button type="button" className="secondary" disabled={traceLoading} onClick={() => void loadFullTrace()}>{traceLoading ? "Loading…" : "Load full trace"}</button>
          {trace && <><h2>Full trace snapshot</h2><p className="muted">Loaded on request. Load again to refresh this snapshot.</p><div className="timeline">{trace.events.map((event, index) => <p key={`${event.kind}-${index}`}><strong>{event.kind.replaceAll("_", " ")}</strong> {event.message}</p>)}</div></>}
          {(trace?.workflow_revisions?.length ?? 0) > 0 && <><h2>Workflow revisions</h2><div className="timeline">{trace!.workflow_revisions.map((revision) => <p key={revision.revision}><strong>Revision {revision.revision} · {revision.status}</strong> {revision.reason}</p>)}</div></>}
          {(trace?.tool_calls?.length ?? 0) > 0 && <><h2>Tool calls</h2><div className="timeline">{trace!.tool_calls.map((call, index) => <p key={`${call.task_id}-${index}`}><strong>{call.tool_name} · {call.status} · rollback {call.rollback_status}</strong> {call.result_excerpt}</p>)}</div></>}
          {(trace?.approvals?.length ?? 0) > 0 && <><h2>Approval decisions</h2><div className="timeline">{trace!.approvals.map((approval, index) => <p key={`${approval.workflow_revision}-${index}`}><strong>Revision {approval.workflow_revision} · {approval.decision}</strong> {approval.comment}</p>)}</div></>}
          {run.error && <p className="error">{run.error}</p>}
        </section>
      )}
    </main>
  );
}
