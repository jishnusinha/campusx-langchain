import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'why', label: 'Why agents?' },
  { id: 'characteristics', label: 'Core traits' },
  { id: 'react', label: 'ReAct pattern' },
  { id: 'split', label: 'Agent vs Executor' },
  { id: 'code', label: 'Code demo' },
  { id: 'langgraph', label: 'LangGraph takeaway' },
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
      </Section>

      <Section id="code" title="Coding a ReAct agent with search + custom weather">
        <CodeBlock
          title="DuckDuckGo search agent"
          code={`from langchain_openai import ChatOpenAI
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
        />

        <p>
          Upgrade with a custom <code>@tool</code> hitting Weatherstack so a single query chains search and
          live weather—for example: capital of Madhya Pradesh, then current conditions in Bhopal.
        </p>
        <CodeBlock
          title="Custom get_weather_data (sketch)"
          code={`import requests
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
        />
        <Callout type="tip" title="Multi-tool trace">
          With <code>verbose=True</code>, watch the agent search for &quot;Bhopal&quot;, then call{' '}
          <code>get_weather_data</code> with that city, then synthesize both observations—classic ReAct in
          action.
        </Callout>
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

      <DocPager path="/agents" />
    </article>
  )
}