import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'roadmap', label: 'Agent roadmap' },
  { id: 'what-is-tool', label: 'What is a tool?' },
  { id: 'builtin', label: 'Built-in tools' },
  { id: 'custom', label: 'Three custom patterns' },
  { id: 'toolkits', label: 'Toolkits' },
]

export default function Tools() {
  return (
    <article className="doc">
      <DocHero
        kicker="Video 16 · Agents & Tools"
        title="Tools in LangChain"
        subtitle="Tools give language models hands and legs—packaged Python functions (or API wrappers) an LLM can select, parameterize, and rely on when reasoning alone is not enough."
        toc={toc}
      />

      <Section id="roadmap" title="Playlist roadmap: building AI agents">
        <FlowDiagram
          nodes={[
            { label: 'Tools (this page)', tone: 'accent' },
            { label: 'Tool calling', tone: 'default' },
            { label: 'Agents', tone: 'warm' },
          ]}
          caption="Third arc of the series—action before autonomy"
        />
        <p>
          You cannot wire an autonomous agent until you know how to define safe, well-described tools and
          how LangChain exposes them as Runnables.
        </p>
      </Section>

      <Section id="what-is-tool" title="What is a tool—and why LLMs need one">
        <FeatureGrid
          items={[
            {
              title: 'LLM strengths',
              body: 'Reasoning (decomposing problems) and language generation (fluent answers from parametric knowledge).',
            },
            {
              title: 'LLM limits',
              body: 'No native ability to hit live APIs, run shell commands, query your SQL database, or book a train ticket—actions need code you control.',
            },
            {
              title: 'Tool definition',
              body: 'A Python function packaged so the model sees a JSON schema: name, description, and typed arguments.',
            },
          ]}
        />
        <FlowDiagram
          nodes={[
            { label: 'LLM reasons', tone: 'ink' },
            { label: 'Chooses tool', tone: 'accent' },
            { label: 'Your code executes', tone: 'warm' },
            { label: 'Observation → answer', tone: 'accent' },
          ]}
          caption="Tools power the Action half of an AI agent"
        />
      </Section>

      <Section id="builtin" title="Built-in tools (langchain_community)">
        <p>
          LangChain ships production-ready tools you import and invoke with <code>.invoke()</code>—tools are
          Runnables, so the same interface applies everywhere.
        </p>
        <ul>
          <li>
            <strong>DuckDuckGoSearchRun</strong> — web search without an API key
          </li>
          <li>
            <strong>WikipediaQueryRun</strong> — article lookup and summarization
          </li>
          <li>
            <strong>PythonREPLTool</strong> — deterministic math and scripting
          </li>
          <li>
            <strong>ShellTool</strong> — real shell commands (dangerous in production)
          </li>
          <li>
            <strong>RequestsGetTool</strong>, Gmail, Slack, SQL connectors, and more
          </li>
        </ul>
        <CodeBlock
          title="DuckDuckGo + ShellTool demo"
          code={`from langchain_community.tools import DuckDuckGoSearchRun, ShellTool

search_tool = DuckDuckGoSearchRun()
print(search_tool.invoke("top news in india today"))

# pip install langchain-experimental
shell_tool = ShellTool()
print(shell_tool.invoke("whoami"))
print(shell_tool.invoke("ls"))`}
        />
        <Callout type="warn">
          <code>ShellTool</code> runs real terminal commands on the host. Sandbox it, restrict commands, or
          avoid it entirely in customer-facing deployments.
        </Callout>
      </Section>

      <Section id="custom" title="Three ways to create custom tools">
        <p>
          Reach for custom tools when you need private APIs, business rules, or database access. Every tool
          exposes <code>name</code>, <code>description</code> (from the docstring), and <code>args</code>{' '}
          (from type hints)—that triplet becomes the JSON schema the LLM reads.
        </p>

        <h3>Method 1 — <code>@tool</code> decorator (~80–90% of cases)</h3>
        <CodeBlock
          code={`from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

print(multiply.invoke({"a": 3, "b": 5}))  # 15
print(multiply.name, multiply.description, multiply.args)`}
        />

        <h3>Method 2 — StructuredTool + Pydantic</h3>
        <p>Stricter validation for production: define an <code>args_schema</code> with Field descriptions.</p>
        <CodeBlock
          code={`from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class MultiplyInput(BaseModel):
    a: int = Field(description="First number")
    b: int = Field(description="Second number")

def multiply_func(a: int, b: int) -> int:
    return a * b

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput,
)`}
        />

        <h3>Method 3 — subclass BaseTool</h3>
        <p>Maximum control—including async <code>_arun</code> for concurrent tool execution.</p>
        <CodeBlock
          code={`from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type

class MultiplyInput(BaseModel):
    a: int = Field(required=True)
    b: int = Field(required=True)

class MultiplyTool(BaseTool):
    name: str = "multiply"
    description: str = "Multiply two numbers"
    args_schema: Type[BaseModel] = MultiplyInput

    def _run(self, a: int, b: int) -> int:
        return a * b`}
        />

        <table className="compare-table">
          <thead>
            <tr>
              <th>Pattern</th>
              <th>Best for</th>
              <th>Validation</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>@tool</td>
              <td>Quick internal utilities, notebooks, demos</td>
              <td>Type hints + docstring</td>
            </tr>
            <tr>
              <td>StructuredTool</td>
              <td>APIs with rich argument docs</td>
              <td>Pydantic schema</td>
            </tr>
            <tr>
              <td>BaseTool subclass</td>
              <td>Async IO, shared base classes, enterprise standards</td>
              <td>Custom _run / _arun</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="toolkits" title="Toolkits: bundling related tools">
        <p>
          A <strong>toolkit</strong> groups tools that serve one integration—think Google Drive upload + search
          + read, or a travel platform&apos;s flight + hotel + cab APIs. You expose a{' '}
          <code>get_tools()</code> method and pass the list to an agent later.
        </p>
        <CodeBlock
          title="Custom MathToolkit"
          code={`from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

class MathToolkit:
    def get_tools(self):
        return [add, multiply]

tools = MathToolkit().get_tools()
for t in tools:
    print(t.name, "=>", t.description)`}
        />
        <Callout type="tip" title="Next video">
          Tools alone do nothing until an LLM can <strong>bind</strong> them, emit structured{' '}
          <code>tool_calls</code>, and let your runtime execute them—that is tool calling.
        </Callout>
      </Section>

      <DocPager path="/tools" />
    </article>
  )
}