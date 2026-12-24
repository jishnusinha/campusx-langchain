import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'
import { UnderstandPython } from '../dsa-with-python/components'

const toc = [
  { id: 'story', label: 'The proposal, not the product' },
  { id: 'recap', label: 'Recap' },
  { id: 'naive', label: 'Naive failures' },
  { id: 'binding', label: 'Tool binding' },
  { id: 'calling', label: 'Tool calling' },
  { id: 'loop', label: 'Execution loop' },
  { id: 'currency', label: 'Currency app' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'agent?', label: 'Is this an agent?' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function ToolCalling() {
  return (
    <article className="doc">
      <DocHero
        kicker="Video 17 · Agents & Tools"
        title="Tool Calling in LangChain"
        subtitle="Binding registers tools with the model, tool calling lets the LLM propose structured actions, and your runtime executes them—keeping safety and side effects under your control."
        toc={toc}
      />

      <Section id="story" title="Story: the model writes a work order">
        <p>
          Yesterday you built a <code>multiply</code> tool and called it yourself:{' '}
          <code>{'multiply.invoke({"a": 3, "b": 10})'}</code> returned <code>30</code>. Today a user
          types “Multiply 3 with 10” into a chat box. Nobody is sitting there to translate that
          sentence into a dict. The model must read the sentence, notice that <code>multiply</code>{' '}
          exists, and write a structured work order. Your code still does the multiplication.
        </p>
        <p>
          That split—proposal versus execution—is the whole video. Binding shows the model the menu.
          Tool calling is the model filling out a ticket. The loop is you cooking the dish and
          bringing the plate back so the model can say “the product is 30.”
        </p>
      </Section>

      <Section id="recap" title="Recap: reasoning vs acting">
        <p>
          LLMs excel at reasoning and fluent answers but cannot mutate databases, post to social networks,
          or read live exchange rates on their own. Tools are packaged functions; this video connects them to
          chat models through <strong>binding</strong>, <strong>calling</strong>, and <strong>execution</strong>.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Bind tools', tone: 'ink' },
            { label: 'Model proposes', tone: 'accent' },
            { label: 'Runtime executes', tone: 'warm' },
            { label: 'Model answers', tone: 'accent' },
          ]}
          caption="Three verbs, one conversation turn"
        />
        <p>
          Binding happens once, when you construct <code>llm_with_tools</code>. The next three arrows
          happen on every user message that needs a tool: the model proposes, your code runs the
          function, the model reads the observation and writes the final sentence.
        </p>
      </Section>

      <Section id="naive" title="What the naive approach gets wrong">
        <p>
          Naive path 1: ask the model to “please multiply 3 and 1000” with no tools bound. The model
          returns text. For small integers it may be right. You still have no structured record of
          which operation ran.
        </p>
        <p>
          Naive path 2: parse the model’s English with regex—“if the message contains multiply, call
          the function.” Users write “what’s 3 times a thousand?” and the regex misses.
        </p>
        <p>
          Naive path 3: let the model emit Python and <code>exec</code> it. That hands execution to
          generated text. Tool calling keeps a closed set of functions and a JSON argument object
          you can validate.
        </p>
      </Section>

      <Section id="binding" title="Tool binding with bind_tools">
        <p>
          <strong>Tool binding</strong> tells the model which tools exist, what each one does (description),
          and which arguments it expects (JSON schema from type hints). In LangChain:
        </p>
        <CodeBlock
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-core
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Given 2 numbers a and b this tool returns their product"""
    return a * b

llm = ChatOpenAI()
llm_with_tools = llm.bind_tools([multiply])`}
          classification="Standalone — API Required"
        />
        <UnderstandPython decoderId="decorator" repoId="tool-calls">
          @tool wraps multiply. The typed arguments become the tool schema. A bare function has no
          schema for bind_tools to send.
        </UnderstandPython>
        <p>
          <code>ChatOpenAI()</code> reads <code>OPENAI_API_KEY</code> from the environment. Load it
          from a <code>.env</code> file or your shell; keep the raw key out of the notebook.{' '}
          <code>bind_tools([multiply])</code> returns a new Runnable. The original <code>llm</code>{' '}
          is unchanged. Under the hood, LangChain converts <code>multiply.name</code>,{' '}
          <code>multiply.description</code>, and <code>multiply.args</code> into the provider’s tool
          schema and sends that schema with every request.
        </p>
        <p>
          <strong>Parameter rationale.</strong> The docstring is longer than Video 16’s “Multiply two
          numbers” on purpose. Binding is when the model first reads that sentence. Mention the
          argument names and the return value so the model fills <code>a</code> and <code>b</code>{' '}
          instead of inventing a single <code>expression</code> field.
        </p>
        <Callout type="warn">
          Not every model supports native tool calling. Use providers and model versions that advertise tool /
          function calling (OpenAI, Anthropic, Gemini, etc.) or fall back to structured-output prompting.
        </Callout>
      </Section>

      <Section id="calling" title="Tool calling: structured tool_calls">
        <p>
          During inference the model may return an <code>AIMessage</code> whose <code>content</code> is empty
          but whose <code>tool_calls</code> list names a tool and suggested arguments. That is a{' '}
          <em>proposal</em>—not execution.
        </p>
        <FeatureGrid
          items={[
            {
              title: '"Hi, how are you?"',
              body: 'Normal AIMessage with text content and no tool_calls.',
            },
            {
              title: '"Multiply 3 with 10"',
              body: "tool_calls: [{ name: 'multiply', args: { a: 3, b: 10 }, id: 'call_...' }]",
            },
          ]}
        />
        <p>
          Inspect both fields every time. Greeting: <code>content</code> holds the hello,{' '}
          <code>tool_calls</code> is <code>[]</code>. Multiply request: <code>content</code> is often
          empty, and <code>tool_calls[0]</code> looks like this intermediate payload:
        </p>
        <CodeBlock
          title="Illustrative tool_calls payload"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

result = llm_with_tools.invoke("Multiply 3 with 10")

result.content
# ""

result.tool_calls
# [
#   {
#     "name": "multiply",
#     "args": {"a": 3, "b": 10},
#     "id": "call_abc123",
#     "type": "tool_call",
#   }
# ]`}
          classification="Continuation"
        />
        <p>
          <code>name</code> must match a bound tool. <code>args</code> must match that tool’s
          schema. <code>id</code> is the correlation token: when you later append a{' '}
          <code>ToolMessage</code>, its <code>tool_call_id</code> must equal this <code>id</code> so
          the model knows which proposal the observation answers.
        </p>
        <Callout type="info" title="Critical clarification">
          The LLM never runs your Python function. LangChain (or your orchestration code) invokes the tool,
          wraps the result in a <code>ToolMessage</code>, and feeds that back so the model can phrase the final
          answer.
        </Callout>
      </Section>

      <Section id="loop" title="Tool execution and the conversation loop">
        <FlowDiagram
          nodes={[
            { label: 'HumanMessage', tone: 'ink' },
            { label: 'LLM → tool_calls', tone: 'accent' },
            { label: 'tool.invoke(call)', tone: 'warm' },
            { label: 'ToolMessage → final reply', tone: 'accent' },
          ]}
          caption="Minimum viable tool-calling turn"
        />
        <p>
          The first arrow is the user utterance, stored as a <code>HumanMessage</code>. The second
          arrow is the bound model returning an <code>AIMessage</code> with <code>tool_calls</code>.
          The third arrow is your process calling <code>multiply.invoke</code> with the full call
          dict. The fourth arrow sends the <code>ToolMessage</code> plus the history back into the
          model, which now writes ordinary text.
        </p>
        <CodeBlock
          title="Three-step loop"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.messages import HumanMessage

messages = [HumanMessage("can you multiply 3 with 1000")]

result = llm_with_tools.invoke(messages)
messages.append(result)

# Pass the full tool_call dict—not only args—so LangChain returns a ToolMessage
tool_result = multiply.invoke(result.tool_calls[0])
messages.append(tool_result)

final_response = llm_with_tools.invoke(messages)
print(final_response.content)
# "The product of 3 and 1000 is 3000."`}
          classification="Continuation"
        />
        <p>
          Walk the list. After the first invoke, <code>messages</code> holds the human question and
          the AI proposal. After <code>multiply.invoke</code>, it also holds the observation{' '}
          <code>3000</code>. The second LLM invoke sees all three messages and can answer in
          English. If you skip appending the <code>AIMessage</code>, the model sees a tool result
          with no matching proposal and often gets confused.
        </p>
        <DiagramFrame caption="Why pass the entire tool_call object?">
          <p>
            Invoking with only <code>result.tool_calls[0][&quot;args&quot;]</code> returns the raw number. Passing the
            full call produces a <code>ToolMessage</code> linked via <code>tool_call_id</code>, which the model needs
            to correlate arguments with observations.
          </p>
        </DiagramFrame>
        <CodeBlock
          title="Two invoke styles, two return types"
          code={`multiply.invoke({"a": 3, "b": 1000})
# 3000   (plain int)

multiply.invoke(result.tool_calls[0])
# ToolMessage(content="3000", tool_call_id="call_abc123", name="multiply")`}
          language="text"
          classification="Illustrative Excerpt"
        />
        <p>
          Use the dict-of-args form when you are unit-testing the function. Use the full tool-call
          form when you are continuing a chat, because the next model call expects a{' '}
          <code>ToolMessage</code> in the history.
        </p>
      </Section>

      <Section id="currency" title="Real-world app: live USD ↔ INR conversion">
        <p>
          Exchange rates drift daily; parametric memory invents stale numbers. The course builds two tools on
          ExchangeRate-API: one fetches the factor, one multiplies amount × rate.
        </p>
        <p>
          Progressive complexity: one tool was enough for multiply. Currency needs a fetch, then a
          calculation that depends on the fetch. That dependency is where hallucinated arguments
          appear.
        </p>
        <CodeBlock
          title="Fetch rate + convert"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install requests langchain-core

import json
import requests
from typing import Annotated
from langchain_core.tools import tool, InjectedToolArg

@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """Fetches the currency conversion factor between base and target currency."""
    url = (
        f"https://v6.exchangerate-api.com/v6/<YOUR_API_KEY>/"
        f"pair/{base_currency}/{target_currency}"
    )
    return requests.get(url).json()

@tool
def convert(
    base_currency_value: int,
    conversion_rate: Annotated[float, InjectedToolArg],
) -> float:
    """Calculates the target currency value using a given conversion rate."""
    return base_currency_value * conversion_rate`}
          classification="Standalone — Offline"
        />
        <p>
          Replace <code>&lt;YOUR_API_KEY&gt;</code> with a key loaded from the environment, for
          example <code>os.environ[&quot;EXCHANGERATE_API_KEY&quot;]</code>.{' '}
          <code>get_conversion_factor</code> returns the parsed JSON, including a{' '}
          <code>conversion_rate</code> field. <code>convert</code> is ordinary multiplication. The
          interesting part is <code>InjectedToolArg</code>: it tells the schema exporter to hide{' '}
          <code>conversion_rate</code> from the model. The model may fill{' '}
          <code>base_currency_value</code>. Your runtime fills the rate.
        </p>

        <h3>Hallucinated intermediate args</h3>
        <p>
          When asked for both the factor and a converted amount in one shot, the model may plan two tool calls
          at once and fill <code>conversion_rate</code> from memory (e.g. 74.53) before the API runs.
        </p>
        <p>
          <strong>InjectedToolArg</strong> marks an argument the LLM must not populate—you inject it after{' '}
          <code>get_conversion_factor</code> returns.
        </p>
        <CodeBlock
          title="Illustrative hallucinated tool_calls (before injection)"
          code={`ai_message.tool_calls
# [
#   {
#     "name": "get_conversion_factor",
#     "args": {"base_currency": "USD", "target_currency": "INR"},
#     "id": "call_rate",
#   },
#   {
#     "name": "convert",
#     "args": {"base_currency_value": 10, "conversion_rate": 74.53},
#     "id": "call_convert",
#   },
# ]
# 74.53 is a remembered guess. The live API might return 83.12 today.`}
          language="text"
          classification="Illustrative Excerpt"
        />

        <CodeBlock
          title="Manual loop with injection"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.messages import HumanMessage
import json

llm_with_tools = llm.bind_tools([get_conversion_factor, convert])
messages = [HumanMessage("Convert 10 USD to INR using the live rate.")]

ai_message = llm_with_tools.invoke(messages)
messages.append(ai_message)

conversion_rate = None
for tool_call in ai_message.tool_calls:
    if tool_call["name"] == "get_conversion_factor":
        tool_message1 = get_conversion_factor.invoke(tool_call)
        conversion_rate = json.loads(tool_message1.content)["conversion_rate"]
        messages.append(tool_message1)
    if tool_call["name"] == "convert" and conversion_rate is not None:
        tool_call["args"]["conversion_rate"] = conversion_rate
        tool_message2 = convert.invoke(tool_call)
        messages.append(tool_message2)

print(llm_with_tools.invoke(messages).content)`}
          classification="Continuation"
        />
        <p>
          The loop is deliberately sequential. First it runs the rate tool and parses JSON from{' '}
          <code>ToolMessage.content</code> (tool results are strings). Then it overwrites{' '}
          <code>tool_call[&quot;args&quot;][&quot;conversion_rate&quot;]</code> with the live number
          and only then calls <code>convert</code>. The guard{' '}
          <code>conversion_rate is not None</code> skips conversion if the rate call has not
          succeeded yet. If the model emits <code>convert</code> before{' '}
          <code>get_conversion_factor</code> in the list, this simple loop can skip conversion—print{' '}
          <code>tool_calls</code> and, in production, sort or re-plan.
        </p>
        <p>
          <strong>Parameter rationale.</strong> Two small tools beat one mega-tool because you can
          inject the rate between them. Returning the full JSON from the first tool keeps the
          observation inspectable. Parsing happens in your loop, where you can handle API errors.
        </p>
      </Section>

      <Section id="dry-run" title="Dry run: multiply, then convert">
        <DiagramFrame caption="Multiply turn, with message list after each arrow">
          <ol>
            <li>
              <code>messages = [HumanMessage(&quot;can you multiply 3 with 1000&quot;)]</code>
            </li>
            <li>
              Model returns <code>tool_calls=[multiply(a=3, b=1000)]</code>. Append that{' '}
              <code>AIMessage</code>.
            </li>
            <li>
              <code>multiply.invoke(tool_call)</code> → <code>ToolMessage(content=&quot;3000&quot;)</code>.
              Append it.
            </li>
            <li>
              Second model invoke → <code>content=&quot;The product of 3 and 1000 is 3000.&quot;</code>
            </li>
          </ol>
        </DiagramFrame>
        <DiagramFrame caption="Currency turn, with injection">
          <ol>
            <li>User asks to convert 10 USD to INR at the live rate.</li>
            <li>
              Model proposes <code>get_conversion_factor(USD, INR)</code> and possibly{' '}
              <code>convert(10, guessed_rate)</code>.
            </li>
            <li>Runtime calls the API. Suppose the live rate is 83.12. Append that ToolMessage.</li>
            <li>
              Runtime writes <code>conversion_rate = 83.12</code> into the convert call, then
              computes <code>831.2</code>.
            </li>
            <li>Final model invoke phrases the rupee amount from the tool observations.</li>
          </ol>
        </DiagramFrame>
      </Section>

      <Section id="agent?" title="Is this an AI agent?">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Manual tool loop (this video)</th>
              <th>True AI agent (next video)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>You wrote the for-loop, JSON parsing, and injection logic.</td>
              <td>Runtime autonomously plans which tools to call and in what order.</td>
            </tr>
            <tr>
              <td>Great for regulated APIs and predictable control flow.</td>
              <td>Better for open-ended goals ("plan my Goa trip").</td>
            </tr>
            <tr>
              <td>Still uses tools + LLM reasoning.</td>
              <td>Adds ReAct Thought → Action → Observation until done.</td>
            </tr>
          </tbody>
        </table>
        <p>
          Keep this distinction for interviews. Tool calling is a capability of the model plus a
          runtime you wrote. An agent is a loop that decides the next tool call from the latest
          observation, without you hard-coding “always fetch the rate first.”
        </p>
        <Callout type="tip">
          You now have all the primitives—bindings, messages, ToolMessages—for{' '}
          <code>create_react_agent</code> and <code>AgentExecutor</code> in the Agents chapter.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Common misconceptions">
        <ul>
          <li>
            <strong>“<code>bind_tools</code> executes the tools.”</strong> Binding only advertises
            schemas. Execution is a later <code>invoke</code> in your code.
          </li>
          <li>
            <strong>“Empty <code>content</code> means the call failed.”</strong> Empty content plus a
            non-empty <code>tool_calls</code> list is the success path for a proposal.
          </li>
          <li>
            <strong>“I can pass only <code>args</code> into the chat loop.”</strong> That returns a
            raw value and drops <code>tool_call_id</code>.
          </li>
          <li>
            <strong>“The model will wait for the API before filling dependent args.”</strong> It may
            emit both calls at once and guess the rate. Inject dependent values yourself.
          </li>
          <li>
            <strong>“This for-loop is already an agent.”</strong> You still own the control flow.
            Agents own the next-step decision.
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
                <code>tool_calls</code> is always empty
              </td>
              <td>Model lacks tool calling, or tools were never bound</td>
              <td>
                Invoke <code>llm_with_tools</code>, not the bare <code>llm</code>; switch to a
                tool-calling model
              </td>
            </tr>
            <tr>
              <td>Second LLM call ignores 3000</td>
              <td>
                History missing the <code>AIMessage</code> or the <code>ToolMessage</code>
              </td>
              <td>Print <code>messages</code> and confirm three items before the final invoke</td>
            </tr>
            <tr>
              <td>
                Provider error about <code>tool_call_id</code>
              </td>
              <td>You appended a raw integer instead of a ToolMessage</td>
              <td>
                Pass the full <code>tool_calls[0]</code> object into <code>tool.invoke</code>
              </td>
            </tr>
            <tr>
              <td>Converted amount uses 74.53</td>
              <td>Guessed rate was never overwritten</td>
              <td>
                Inject the live <code>conversion_rate</code> before <code>convert.invoke</code>
              </td>
            </tr>
            <tr>
              <td>
                <code>json.loads</code> fails on the rate message
              </td>
              <td>API returned an error string or HTML</td>
              <td>Print <code>tool_message1.content</code> and check the API key and currency codes</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Read the payload">
          The model returns empty <code>content</code> and{' '}
          <code>{'tool_calls = [{"name": "multiply", "args": {"a": 3, "b": 10}, "id": "call_9"}]'}</code>.
          Has multiplication happened? What should your code do next?
        </Callout>
        <p>
          <strong>Solution.</strong> Multiplication has not happened. Call{' '}
          <code>multiply.invoke(tool_calls[0])</code>, append the resulting <code>ToolMessage</code>,
          and invoke the model again with the full history.
        </p>
        <Callout type="exercise" title="Exercise 2 — Args versus full call">
          You run <code>{'multiply.invoke({"a": 3, "b": 10})'}</code> and append the return value to{' '}
          <code>messages</code>. Why can the next chat completion fail or ignore the result?
        </Callout>
        <p>
          <strong>Solution.</strong> The return value is the integer <code>30</code>, not a{' '}
          <code>ToolMessage</code>. The history lacks <code>tool_call_id=&quot;call_9&quot;</code>,
          so the provider cannot match the observation to the proposal.
        </p>
        <Callout type="exercise" title="Exercise 3 — Stop the stale rate">
          The convert tool currently lets the model fill <code>conversion_rate</code>. Name two
          changes that force the live API value to be used.
        </Callout>
        <p>
          <strong>Solution.</strong> Mark <code>conversion_rate</code> with{' '}
          <code>InjectedToolArg</code> so the model cannot see it, and in the runtime loop assign{' '}
          <code>tool_call[&quot;args&quot;][&quot;conversion_rate&quot;]</code> from the parsed
          ExchangeRate-API response before calling <code>convert</code>.
        </p>
      </Section>

      <DocPager path="/tool-calling" />
    </article>
  )
}
