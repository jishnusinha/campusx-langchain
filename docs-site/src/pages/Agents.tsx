import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'One sentence, many tabs' },
  { id: 'why', label: 'Why agents?' },
  { id: 'naive', label: 'Naive failures' },
  { id: 'characteristics', label: 'Core traits' },
  { id: 'react', label: 'ReAct pattern' },
  { id: 'split', label: 'Agent vs Executor' },
  { id: 'code', label: 'Code demo' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'langgraph', label: 'LangGraph takeaway' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function Agents() {
  return (
    <article className="doc">
      <DocHero
        kicker="Video 18 · Agents & Tools"
        title="AI Agents in LangChain"
        subtitle="An agent receives a high-level goal, plans steps, selects tools, remembers observations, and adapts—turning a multi-tab research sprint into one conversational request."
        toc={toc}
      />

      <Section id="story" title="Story: one sentence, many tabs">
        <p>
          You have a week off in May and a vague plan: Delhi to Goa, trains if possible, a hotel near
          the beach. Your browser fills with IRCTC, hotel maps, weather, and notes. Each tab answers
          one sub-question. You are the runtime: you decide what to search next, you remember that
          the overnight train is sold out, and you rewrite the itinerary.
        </p>
        <p>
          An AI agent is that runtime, written down. The LLM still reasons. Tools still act. The new
          piece is a loop that keeps going until the goal is met. Video 17 made you write the
          for-loop. This video hands the loop to <code>AgentExecutor</code> and asks the model to
          choose the next action from the latest observation.
        </p>
      </Section>

      <Section id="why" title="Why AI agents? The Goa trip example">
        <p>
          Planning Delhi → Goa (May 1–7) by hand means juggling trains, hotels, local transport, day-wise
          itineraries, budgets, and confirmations across dozens of sites. An AI agent reframes that as a single
          goal:{' '}
          <em>
            &quot;Create a budget travel itinerary from Delhi to Goa, 1 May–7 May, with train options and a
            hotel near the beach.&quot;
          </em>
        </p>
        <p>
          The LLM supplies reasoning and natural language; tools supply execution (search, weather APIs,
          booking endpoints). Together they behave like an assistant with hands—not just a chatbot.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'User goal', tone: 'ink' },
            { label: 'Agent plans', tone: 'accent' },
            { label: 'Tools act', tone: 'warm' },
            { label: 'Summarized outcome', tone: 'accent' },
          ]}
          caption="Multi-step workflows collapse into one thread of conversation"
        />
        <p>
          The first arrow is the high-level request, not a tool name. The second arrow is
          decomposition: trains, then hotel, then weather. The third arrow is real API or search
          calls. The fourth arrow is a single itinerary written after those observations return. If
          a train is sold out, the loop goes back to planning instead of stopping at the first error.
        </p>
      </Section>

      <Section id="naive" title="What the naive approach gets wrong">
        <p>
          Naive path 1: one prompt, no tools. The model writes a confident Goa itinerary with
          invented train numbers and hotel prices. It cannot see live availability.
        </p>
        <p>
          Naive path 2: you hard-code the Video 17 loop—“always search trains, then always search
          hotels.” That works until the user asks only for the capital of Madhya Pradesh and its
          weather. A fixed script cannot skip unused steps or add a search you did not foresee.
        </p>
        <p>
          Naive path 3: give the model tools but stop after the first call. “Population of the
          capital of France” needs two searches. One observation is not the answer.
        </p>
        <Callout type="warn" title="Watch out">
          Autonomy without a stop condition becomes an infinite tool loop. Executors need a finish
          signal, a max-iteration cap, and tools that cannot take unbounded destructive actions.
        </Callout>
      </Section>

      <Section id="characteristics" title="What defines an AI agent?">
        <FeatureGrid
          items={[
            {
              title: 'Goal-driven',
              body: 'Starts from an outcome, not a scripted sequence of API calls you hard-coded.',
            },
            {
              title: 'Planning & decomposition',
              body: 'Breaks "trip to Goa" into search, compare, confirm, and summarize subtasks.',
            },
            {
              title: 'Tool awareness',
              body: 'Knows which tools exist and picks the right one per step (search vs weather vs SQL).',
            },
            {
              title: 'Context / memory',
              body: 'Carries preferences, prior observations, and partial results across turns.',
            },
            {
              title: 'Adaptability',
              body: 'Recovers when an API fails or a venue is closed—re-plans instead of crashing.',
            },
          ]}
        />
        <p>
          <strong>Intuition.</strong> A chain is a recipe: step 1, step 2, step 3, always. An agent
          is a cook with a goal (“dinner for four”) who tastes, checks the fridge, and changes the
          next step. Memory is the tasting notes. Tools are the stove and the pantry. The LLM is
          the cook’s judgment.
        </p>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Component</th>
              <th>Role</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>LLM</td>
              <td>Reasoning engine—thought, planning, final natural-language answers.</td>
            </tr>
            <tr>
              <td>Tools</td>
              <td>Action layer—HTTP, SQL, Python, search, proprietary APIs.</td>
            </tr>
            <tr>
              <td>Agent runtime</td>
              <td>Loop that decides when to act, executes tools, and stops at a finish state.</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="react" title="The ReAct design pattern">
        <p>
          <strong>ReAct</strong> (Reasoning + Acting) runs a loop of Thought → Action → Observation until the
          model emits a final answer. It keeps reasoning auditable—every step is logged when{' '}
          <code>verbose=True</code>.
        </p>
        <DiagramFrame caption='Example trace: "Population of the capital of France"'>
          <ol>
            <li>
              <strong>Thought:</strong> need the capital → <strong>Action:</strong> search &quot;capital of
              France&quot; → <strong>Observation:</strong> Paris
            </li>
            <li>
              <strong>Thought:</strong> need population → <strong>Action:</strong> search &quot;population of
              Paris&quot; → <strong>Observation:</strong> ~2.1 million
            </li>
            <li>
              <strong>Final Answer:</strong> Paris is the capital; population about 2.1 million → loop ends
            </li>
          </ol>
        </DiagramFrame>
        <FlowDiagram
          nodes={[
            { label: 'Thought', tone: 'ink' },
            { label: 'Action + input', tone: 'accent' },
            { label: 'Observation', tone: 'warm' },
            { label: '… repeat …', tone: 'default' },
          ]}
          caption="ReAct synergizes chain-of-thought with tool use"
        />
        <p>
          Thought is private planning written into the scratchpad. Action names a tool and an input
          string. Observation is the tool’s return text, appended so the next Thought can read it.
          The repeat arrow fires only while the model still needs a fact. Final Answer is the exit:
          the executor returns <code>output</code> and stops calling tools.
        </p>
        <p>
          Chain-of-thought alone would let the model guess Paris and guess 2.1 million. Acting alone
          would search without a plan. ReAct alternates the two so each search is motivated and each
          guess can be checked.
        </p>
        <CodeBlock
          title="Illustrative ReAct scratchpad"
          code={`Question: Population of the capital of France?

Thought: I need the capital city first.
Action: duckduckgo_search
Action Input: capital of France
Observation: Paris is the capital of France.

Thought: Now I need the population of Paris.
Action: duckduckgo_search
Action Input: population of Paris
Observation: Paris population is about 2.1 million.

Thought: I now know the capital and the population.
Final Answer: Paris is the capital of France, with a population of about 2.1 million.`}
          language="text"
          classification="Illustrative Excerpt"
        />
      </Section>

      <Section id="split" title="Agent vs AgentExecutor">
        <p>LangChain splits responsibilities so you can test decision logic separately from the runtime loop.</p>
        <FeatureGrid
          items={[
            {
              title: 'Agent (create_react_agent)',
              body: 'Decision-maker. Inputs: LLM, tools, ReAct prompt. Given user input + agent_scratchpad, outputs AgentAction (tool + input) or AgentFinish (final text).',
            },
            {
              title: 'AgentExecutor',
              body: 'Orchestrator. Runs the loop: call agent → if AgentAction, execute tool → append Observation to scratchpad → call agent again until AgentFinish.',
            },
          ]}
        />
        <Callout type="info">
          Think of the <strong>Agent</strong> as the strategist and <strong>AgentExecutor</strong> as the
          project manager who actually dispatches work and collects results.
        </Callout>
        <p>
          Progressive complexity: first the agent object can be invoked with a scratchpad and you
          inspect whether it returned an action or a finish. Then the executor hides that loop.{' '}
          <code>agent_scratchpad</code> is the growing transcript of Thought / Action / Observation.
          Without it, the model would forget that it already searched “capital of France.”
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Executor calls Agent', tone: 'ink' },
            { label: 'AgentAction?', tone: 'accent' },
            { label: 'Run tool', tone: 'warm' },
            { label: 'AgentFinish → output', tone: 'accent' },
          ]}
          caption="Executor loop: act while the agent still requests tools"
        />
        <p>
          If the agent returns <code>AgentAction</code>, the executor runs the named tool and loops.
          If the agent returns <code>AgentFinish</code>, the executor packages{' '}
          <code>{'{'}&quot;output&quot;: ...{'}'}</code> and returns to your code.
        </p>
      </Section>

      <Section id="code" title="Coding a ReAct agent with search + custom weather">
        <p>
          Load <code>OPENAI_API_KEY</code> from the environment before constructing{' '}
          <code>ChatOpenAI</code>. The hub prompt and the executor both assume a tool-calling or
          ReAct-capable chat model.
        </p>
        <CodeBlock
          title="DuckDuckGo search agent"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-community langchain
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

search_tool = DuckDuckGoSearchRun()
llm = ChatOpenAI()

prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm=llm, tools=[search_tool], prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool],
    verbose=True,
)

response = agent_executor.invoke({
    "input": "What are the 3 ways to reach Goa from Delhi by public transport?",
})
print(response["output"])`}
          classification="Standalone — API Required"
        />
        <p>
          Line by line: <code>DuckDuckGoSearchRun</code> is the only action available.{' '}
          <code>hub.pull(&quot;hwchase17/react&quot;)</code> downloads the classic ReAct prompt that
          asks the model to write Thought, Action, Action Input, and Observation in a parseable
          format. <code>create_react_agent</code> binds LLM + tools + that prompt into the
          decision-maker. <code>AgentExecutor</code> needs the same tools list so it can dispatch
          by name. <code>verbose=True</code> prints the scratchpad; leave it on while learning.{' '}
          <code>invoke</code> takes a dict with key <code>input</code> because the hub prompt
          expects that variable. The return dict’s <code>output</code> key is the final answer.
        </p>
        <p>
          <strong>Parameter rationale.</strong> One search tool is enough to learn the loop. The
          classic hub prompt is the teaching default; production systems often switch to
          tool-calling agents that emit structured <code>tool_calls</code> instead of text actions.
          Pass the user goal as <code>input</code>, matching the prompt, or the chain fails with a
          missing-variable error.
        </p>

        <p>
          Upgrade with a custom <code>@tool</code> hitting Weatherstack so a single query chains search and
          live weather—for example: capital of Madhya Pradesh, then current conditions in Bhopal.
        </p>
        <CodeBlock
          title="Custom get_weather_data (sketch)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install requests langchain-core

import requests
from langchain_core.tools import tool

@tool
def get_weather_data(city: str) -> str:
    """Returns current weather for a city using the Weatherstack API."""
    url = "http://api.weatherstack.com/current"
    params = {"access_key": "<YOUR_KEY>", "query": city}
    return requests.get(url, params=params).json()

tools = [search_tool, get_weather_data]
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

agent_executor.invoke({
    "input": "Find the capital of Madhya Pradesh, then describe its current weather.",
})`}
          classification="Continuation"
        />
        <p>
          Replace <code>&lt;YOUR_KEY&gt;</code> with <code>os.environ[&quot;WEATHERSTACK_API_KEY&quot;]</code>.
          The docstring matters: the agent chooses <code>get_weather_data</code> only if the
          description says it returns current weather for a city. Rebuild both the agent and the
          executor after you change the tools list; an old executor will not see the new function.
        </p>
        <Callout type="tip" title="Multi-tool trace">
          With <code>verbose=True</code>, watch the agent search for &quot;Bhopal&quot;, then call{' '}
          <code>get_weather_data</code> with that city, then synthesize both observations—classic ReAct in
          action.
        </Callout>
        <CodeBlock
          title="Illustrative multi-tool ReAct trace"
          code={`Input: Find the capital of Madhya Pradesh, then describe its current weather.

Thought: I should look up the capital first.
Action: duckduckgo_search
Action Input: capital of Madhya Pradesh
Observation: Bhopal is the capital of Madhya Pradesh.

Thought: I need live weather for Bhopal, so I should use the weather tool.
Action: get_weather_data
Action Input: Bhopal
Observation: {"location": {"name": "Bhopal"}, "current": {"temperature": 31, "weather_descriptions": ["Sunny"]}}

Thought: I have the capital and the current conditions.
Final Answer: The capital of Madhya Pradesh is Bhopal. It is currently sunny and about 31°C.`}
          language="text"
          classification="Illustrative Excerpt"
        />
      </Section>

      <Section id="dry-run" title="Dry run: Goa transport question">
        <DiagramFrame caption="Executor steps for the public-transport question">
          <ol>
            <li>
              You call <code>{'agent_executor.invoke({"input": "What are the 3 ways to reach Goa from Delhi by public transport?"})'}</code>.
            </li>
            <li>
              Agent reads the ReAct prompt plus an empty scratchpad and returns{' '}
              <code>AgentAction(tool=&quot;duckduckgo_search&quot;, tool_input=&quot;Delhi to Goa public transport&quot;)</code>.
            </li>
            <li>Executor runs search. Observation lists trains, flights, and buses (live text).</li>
            <li>
              Agent may search again for train duration or bus operators if the first observation
              is thin.
            </li>
            <li>
              Agent returns <code>AgentFinish</code> with three modes. Executor yields{' '}
              <code>{'{"output": "..."}'}</code>.
            </li>
          </ol>
        </DiagramFrame>
        <p>
          Compare this with Video 17. There you wrote the for-loop and the injection rules. Here the
          executor owns the loop, and the model owns the choice of query string. You still own the
          tool list, the API keys, and the decision to keep <code>verbose=True</code> until the
          traces look sane.
        </p>
      </Section>

      <Section id="langgraph" title="Playlist takeaway: LangGraph for production">
        <p>
          <code>AgentExecutor</code> is excellent for learning and prototypes: one loop, hub prompts, and a
          handful of tools. Production systems often outgrow it—branching workflows, human-in-the-loop
          approvals, persistent checkpoints, and fine-grained retries map more naturally to{' '}
          <strong>LangGraph</strong>, where you define agents as explicit graphs (nodes = steps, edges =
          transitions) instead of a single opaque while-loop.
        </p>
        <FeatureGrid
          items={[
            {
              title: 'When AgentExecutor is enough',
              body: 'Demos, internal copilots, controlled tool sets, straightforward ReAct.',
            },
            {
              title: 'When to reach for LangGraph',
              body: 'Multi-agent handoffs, cyclic graphs, state persistence, streaming, and production observability.',
            },
            {
              title: 'Continuity from this course',
              body: 'Same LLM + tools + messages—you are now choosing how much autonomy and structure the runtime provides.',
            },
          ]}
        />
        <Callout type="info" title="Continue with LangGraph Engineering">
          You moved from models and LCEL → RAG over private data → tools → tool calling → autonomous agents.
          After Advanced RAG, continue with the <a href={`${import.meta.env.BASE_URL}langgraph`}>LangGraph Engineering</a> curriculum
          for explicit graphs, checkpoints, approvals and bounded tool loops. Then use the{' '}
          <a href={`${import.meta.env.BASE_URL}langsmith`}>LangSmith and advanced agent</a> chapters
          for tracing, evaluation and release gates.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Common misconceptions">
        <ul>
          <li>
            <strong>“An agent is just a longer prompt.”</strong> The loop, the tools, and the
            scratchpad are what make later steps depend on earlier observations.
          </li>
          <li>
            <strong>“<code>create_react_agent</code> runs the tools.”</strong> The agent proposes{' '}
            <code>AgentAction</code>. The executor runs the tool.
          </li>
          <li>
            <strong>“verbose=True changes the answer.”</strong> It prints the trace. The loop is the
            same; you can finally see it.
          </li>
          <li>
            <strong>“More tools always make a better agent.”</strong> Extra overlapping tools confuse
            selection. Add a tool when a real observation is missing.
          </li>
          <li>
            <strong>“AgentExecutor is the production end state.”</strong> It is the teaching runtime.
            LangGraph is the usual next architecture when you need branches, approvals, and
            checkpoints.
          </li>
        </ul>
      </Section>

      <Section id="troubleshooting" title="Troubleshooting">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Symptom</th>
              <th>Likely cause</th>
              <th>What to try</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Missing variable <code>input</code> or <code>agent_scratchpad</code></td>
              <td>Invoke dict or prompt placeholders do not match</td>
              <td>
                Pass <code>{'{"input": "..."}'}</code> and keep the hub ReAct prompt
              </td>
            </tr>
            <tr>
              <td>Agent never calls the weather tool</td>
              <td>Tool missing from the agent or executor list, or weak docstring</td>
              <td>Rebuild both objects with <code>tools = [search_tool, get_weather_data]</code></td>
            </tr>
            <tr>
              <td>Loop repeats the same search</td>
              <td>Observation not reaching the scratchpad, or the tool returns empty text</td>
              <td>
                Set <code>verbose=True</code> and print the raw tool output
              </td>
            </tr>
            <tr>
              <td>Hub pull fails</td>
              <td>No network, or LangChain Hub is unreachable</td>
              <td>Retry; cache the prompt locally after the first successful pull</td>
            </tr>
            <tr>
              <td>Weather JSON error</td>
              <td>Missing Weatherstack key or bad city string</td>
              <td>Load the key from the environment and test the tool with <code>.invoke</code> alone</td>
            </tr>
            <tr>
              <td>Executor hits max iterations</td>
              <td>Goal is too open-ended or tools cannot answer it</td>
              <td>Narrow the question, improve tool descriptions, or raise the cap deliberately</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Label the ReAct step">
          The scratchpad shows <code>Observation: Paris is the capital of France.</code> What must
          the next Thought accomplish before a Final Answer about population is honest?
        </Callout>
        <p>
          <strong>Solution.</strong> The next Thought should decide to look up the population of
          Paris, then emit an Action that searches or queries that fact. Final Answer waits until
          that second Observation arrives.
        </p>
        <Callout type="exercise" title="Exercise 2 — Agent or Executor?">
          A log line says <code>Invoking duckduckgo_search with Delhi to Goa trains</code>. Which
          object dispatched the tool, and which object chose the tool name?
        </Callout>
        <p>
          <strong>Solution.</strong> The agent chose <code>duckduckgo_search</code> and the input
          string. <code>AgentExecutor</code> dispatched the call and will append the observation.
        </p>
        <Callout type="exercise" title="Exercise 3 — Why two tools?">
          For “capital of Madhya Pradesh, then its weather,” why is search-only usually worse than
          search plus <code>get_weather_data</code>?
        </Callout>
        <p>
          <strong>Solution.</strong> Search can find the capital and maybe a stale weather snippet.
          The Weatherstack tool returns current conditions for the city named in the first
          observation. The ReAct loop exists so the second action can use the first observation
          (“Bhopal”) as its input.
        </p>
      </Section>

      <DocPager path="/agents" />
    </article>
  )
}
