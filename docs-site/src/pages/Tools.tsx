import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'The calculator moment' },
  { id: 'roadmap', label: 'Agent roadmap' },
  { id: 'naive', label: 'Naive failures' },
  { id: 'what-is-tool', label: 'What is a tool?' },
  { id: 'builtin', label: 'Built-in tools' },
  { id: 'custom', label: 'Three custom patterns' },
  { id: 'toolkits', label: 'Toolkits' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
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

      <Section id="story" title="Story: the model that cannot multiply reliably">
        <p>
          You ask a chat model: <em>“What is 3 times 5?”</em> It usually answers 15. Ask{' '}
          <em>“What is 48391 times 772?”</em> and the same model may invent a confident integer.
          Language models predict tokens. Arithmetic, live weather, and your SQL database are jobs
          for code.
        </p>
        <p>
          This video is the first Agents &amp; Tools chapter. You will package Python functions so a
          model can later <em>choose</em> them. Video 17 teaches the model to emit a structured call.
          Video 18 lets a runtime loop those calls until a goal is done. Today the function itself is
          the lesson.
        </p>
      </Section>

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
          Read the arrows as prerequisites. First you define a tool with a name, a description, and
          typed arguments. Next the model learns to propose a call against that schema. Last, an
          agent runtime repeats propose → execute → observe. Skipping ahead to agents with vague
          tools produces loops that call the wrong function with the wrong arguments.
        </p>
        <p>
          You cannot wire an autonomous agent until you know how to define safe, well-described tools and
          how LangChain exposes them as Runnables.
        </p>
      </Section>

      <Section id="naive" title="What the naive approach gets wrong">
        <p>
          A beginner often writes: “I will tell the model to multiply, and I will paste the numbers
          into Python myself.” That works for one homework problem. It fails as soon as the user
          says “search today’s news, then convert 10 USD to INR.” You cannot hand-route every
          possible request.
        </p>
        <p>
          Another naive path is to let the model print Python and <code>eval</code> the string. That
          mixes untrusted text with execution. A LangChain tool is a named function you wrote. The
          model may suggest arguments. Your runtime decides whether to run it.
        </p>
        <Callout type="warn" title="Watch out">
          A tool description is part of the safety surface. If the description is vague, the model
          will call the tool for the wrong jobs. If the function can delete files, no description
          makes that safe for a public chatbot.
        </Callout>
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
        <p>
          The first arrow is thought: the model decides it lacks a fact or a calculation. The second
          arrow is a choice among the tools you registered. The third arrow is the only place side
          effects happen—your Python, your API keys, your database. The fourth arrow feeds the
          function’s return value back as an observation the model can quote.
        </p>
        <p>
          <strong>Intuition.</strong> A tool is a labeled appliance. The model reads the label
          (“Multiply two numbers”) and the plug shape (two integers). It does not open the appliance.
          LangChain’s job on this page is to attach that label and plug shape to an ordinary
          function, then let you call the appliance yourself with <code>.invoke()</code>.
        </p>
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
        <p>
          Progressive complexity starts here: call a built-in tool yourself, with no LLM in the
          loop. If <code>DuckDuckGoSearchRun().invoke(&quot;top news in india today&quot;)</code>{' '}
          already returns text, you know the action layer works. Binding that tool to a model is the
          next video.
        </p>
        <CodeBlock
          title="DuckDuckGo + ShellTool demo"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

from langchain_community.tools import DuckDuckGoSearchRun, ShellTool

search_tool = DuckDuckGoSearchRun()
print(search_tool.invoke("top news in india today"))

# pip install langchain-experimental
shell_tool = ShellTool()
print(shell_tool.invoke("whoami"))
print(shell_tool.invoke("ls"))`}
          classification="Standalone — Offline"
        />
        <p>
          <code>DuckDuckGoSearchRun</code> takes a query string and returns a text digest of search
          hits. No API key is required, which makes it the course’s first live-data demo.{' '}
          <code>ShellTool</code> lives in <code>langchain-experimental</code> because it forwards
          strings to the host shell. <code>whoami</code> prints the current user.{' '}
          <code>ls</code> lists the working directory. Those two commands are classroom-safe on your
          own machine. The same tool would also accept destructive commands if a model or a user
          supplied them.
        </p>
        <Callout type="warn">
          <code>ShellTool</code> runs real terminal commands on the host. Sandbox it, restrict commands, or
          avoid it entirely in customer-facing deployments.
        </Callout>
        <CodeBlock
          title="Illustrative intermediate values"
          code={`search_tool.name
# "duckduckgo_search"

search_tool.invoke("top news in india today")
# "1. ... headline ...  2. ... headline ..."   # live text; wording changes

shell_tool.invoke("whoami")
# "your-username"`}
          language="text"
          classification="Illustrative Excerpt"
        />
      </Section>

      <Section id="custom" title="Three ways to create custom tools">
        <p>
          Reach for custom tools when you need private APIs, business rules, or database access. Every tool
          exposes <code>name</code>, <code>description</code> (from the docstring), and <code>args</code>{' '}
          (from type hints)—that triplet becomes the JSON schema the LLM reads.
        </p>
        <p>
          Print that triplet after you define a tool. If <code>description</code> is empty, the model
          later has nothing to match against the user request. If <code>args</code> shows strings
          where you meant integers, fix the type hints before you bind the tool.
        </p>

        <h3>Method 1 — <code>@tool</code> decorator (~80–90% of cases)</h3>
        <CodeBlock
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

print(multiply.invoke({"a": 3, "b": 5}))  # 15
print(multiply.name, multiply.description, multiply.args)`}
          classification="Standalone — Offline"
        />
        <p>
          The decorator reads the function name as <code>name</code>, the docstring as{' '}
          <code>description</code>, and the annotations as the argument schema.{' '}
          <code>invoke</code> takes a dict whose keys match the parameter names. The return value is
          the integer <code>15</code>. This is the pattern you will reuse for weather, currency, and
          internal APIs.
        </p>
        <CodeBlock
          title="What print shows after @tool"
          code={`multiply.name
# "multiply"

multiply.description
# "Multiply two numbers"

multiply.args
# {"a": {"title": "A", "type": "integer"}, "b": {"title": "B", "type": "integer"}}`}
          language="text"
          classification="Illustrative Excerpt"
        />

        <h3>Method 2 — StructuredTool + Pydantic</h3>
        <p>Stricter validation for production: define an <code>args_schema</code> with Field descriptions.</p>
        <CodeBlock
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain pydantic

from langchain.tools import StructuredTool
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
          classification="Standalone — Offline"
        />
        <p>
          Pydantic earns its keep when argument meaning is easy to get wrong. “First number” and
          “Second number” travel into the JSON schema the model sees. If a caller passes{' '}
          <code>a=&quot;three&quot;</code>, validation fails before <code>multiply_func</code> runs.{' '}
          <code>from_function</code> keeps the implementation as a plain Python function, which is
          easier to unit-test than a class.
        </p>

        <h3>Method 3 — subclass BaseTool</h3>
        <p>Maximum control—including async <code>_arun</code> for concurrent tool execution.</p>
        <CodeBlock
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain pydantic

from langchain.tools import BaseTool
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
          classification="Standalone — Offline"
        />
        <p>
          Subclassing is the escape hatch. You own <code>_run</code> for sync work and can add{' '}
          <code>_arun</code> for async HTTP. Enterprise codebases sometimes require this shape so
          every tool shares logging, auth, and metrics in a base class. For a notebook multiply
          demo, <code>@tool</code> is enough.
        </p>
        <p>
          <strong>Parameter rationale.</strong> Prefer <code>@tool</code> until you need per-argument
          Field docs or custom runtime hooks. Add Pydantic when the model keeps filling the wrong
          field. Subclass when you need async, inheritance, or non-function construction.
        </p>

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
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.tools import tool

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
          classification="Standalone — Offline"
        />
        <p>
          The toolkit class is a bag with one method. <code>get_tools()</code> returns the list an
          agent constructor expects. Printing names and descriptions is the review step: if two
          tools share a vague description, the model will confuse them later.
        </p>
        <CodeBlock
          title="Toolkit dry-run output"
          code={`add => Add two numbers
multiply => Multiply two numbers`}
          language="text"
          classification="Illustrative Excerpt"
        />
        <Callout type="tip" title="Next video">
          Tools alone do nothing until an LLM can <strong>bind</strong> them, emit structured{' '}
          <code>tool_calls</code>, and let your runtime execute them—that is tool calling.
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry run: invoke a custom tool with no LLM">
        <DiagramFrame caption="Manual tool use before any model is involved">
          <ol>
            <li>
              Define <code>multiply</code> with <code>@tool</code> and a docstring.
            </li>
            <li>
              Print <code>name</code>, <code>description</code>, and <code>args</code>. Confirm the
              schema says two integers.
            </li>
            <li>
              Call <code>{'multiply.invoke({"a": 3, "b": 5})'}</code> and
              expect <code>15</code>.
            </li>
            <li>
              Call <code>DuckDuckGoSearchRun().invoke(...)</code> and expect a text digest.
            </li>
            <li>
              Bundle <code>add</code> and <code>multiply</code> in <code>MathToolkit</code> and print
              both descriptions.
            </li>
          </ol>
        </DiagramFrame>
        <p>
          If step 3 already works, the Python is correct. Tool calling in the next video only adds a
          model that <em>proposes</em> the dict <code>{'{"a": 3, "b": 5}'}</code>.
          Execution stays this same <code>invoke</code>.
        </p>
      </Section>

      <Section id="misconceptions" title="Common misconceptions">
        <ul>
          <li>
            <strong>“The LLM runs the tool.”</strong> The LLM proposes. Your process executes.
          </li>
          <li>
            <strong>“Any Python function is already a tool.”</strong> The model needs a name,
            description, and argument schema. The decorator or class adds those.
          </li>
          <li>
            <strong>“Built-in tools are always safe.”</strong> Search is usually fine.{' '}
            <code>ShellTool</code> and <code>PythonREPLTool</code> execute code or commands.
          </li>
          <li>
            <strong>“A toolkit is a different kind of tool.”</strong> A toolkit is a list factory.
            Agents still receive individual tools.
          </li>
          <li>
            <strong>“I must subclass BaseTool for every project.”</strong> Most CampusX tools use{' '}
            <code>@tool</code>.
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
              <td>
                <code>multiply.invoke(3, 5)</code> fails
              </td>
              <td>Tools expect a dict or a tool-call object</td>
              <td>
                Pass <code>{'{"a": 3, "b": 5}'}</code>
              </td>
            </tr>
            <tr>
              <td>Empty <code>description</code></td>
              <td>Missing docstring on an <code>@tool</code> function</td>
              <td>Add a one-line docstring that says when to use the tool</td>
            </tr>
            <tr>
              <td>
                <code>ShellTool</code> import error
              </td>
              <td>
                <code>langchain-experimental</code> is not installed
              </td>
              <td>
                <code>pip install langchain-experimental</code>
              </td>
            </tr>
            <tr>
              <td>Search returns an error string</td>
              <td>Network block or DuckDuckGo rate limit</td>
              <td>Retry later; keep a fallback Wikipedia tool for class demos</td>
            </tr>
            <tr>
              <td>Pydantic validation error</td>
              <td>Wrong type, for example <code>a=&quot;3&quot;</code> with a strict schema</td>
              <td>Pass integers, or coerce types in the schema deliberately</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Read the schema">
          After decorating <code>multiply</code>, which three attributes would you print before
          binding the tool to a model, and what should each one contain?
        </Callout>
        <p>
          <strong>Solution.</strong> <code>name</code> → <code>multiply</code>.{' '}
          <code>description</code> → <code>Multiply two numbers</code> (the docstring).{' '}
          <code>args</code> → integer fields <code>a</code> and <code>b</code>.
        </p>
        <Callout type="exercise" title="Exercise 2 — Pick a pattern">
          You wrap a payments API. Each argument needs a human description, and invalid currency
          codes must fail before the HTTP call. Which of the three custom patterns fits best?
        </Callout>
        <p>
          <strong>Solution.</strong> <code>StructuredTool</code> with a Pydantic{' '}
          <code>args_schema</code>. Field descriptions guide the model; Pydantic rejects bad codes
          before <code>requests</code> runs. Subclass <code>BaseTool</code> only if you also need
          async or a shared enterprise base class.
        </p>
        <Callout type="exercise" title="Exercise 3 — Safety review">
          A teammate wants to give a public Streamlit chatbot <code>ShellTool</code> so users can
          “run helpful commands.” What do you change?
        </Callout>
        <p>
          <strong>Solution.</strong> Remove <code>ShellTool</code> from the customer-facing tool
          list. Replace it with narrow tools such as “get order status” that cannot run arbitrary
          commands. If a shell is required internally, sandbox it and allow-list commands.
        </p>
      </Section>

      <DocPager path="/tools" />
    </article>
  )
}
