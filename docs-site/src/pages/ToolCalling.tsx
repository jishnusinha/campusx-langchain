import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'recap', label: 'Recap' },
  { id: 'binding', label: 'Tool binding' },
  { id: 'calling', label: 'Tool calling' },
  { id: 'loop', label: 'Execution loop' },
  { id: 'currency', label: 'Currency app' },
  { id: 'agent?', label: 'Is this an agent?' },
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

      <Section id="recap" title="Recap: reasoning vs acting">
        <p>
          LLMs excel at reasoning and fluent answers but cannot mutate databases, post to social networks,
          or read live exchange rates on their own. Tools are packaged functions; this video connects them to
          chat models through <strong>binding</strong>, <strong>calling</strong>, and <strong>execution</strong>.
        </p>
      </Section>

      <Section id="binding" title="Tool binding with bind_tools">
        <p>
          <strong>Tool binding</strong> tells the model which tools exist, what each one does (description),
          and which arguments it expects (JSON schema from type hints). In LangChain:
        </p>
        <CodeBlock
          code={`from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Given 2 numbers a and b this tool returns their product"""
    return a * b

llm = ChatOpenAI()
llm_with_tools = llm.bind_tools([multiply])`}
        />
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
        <CodeBlock
          title="Three-step loop"
          code={`from langchain_core.messages import HumanMessage

messages = [HumanMessage("can you multiply 3 with 1000")]

result = llm_with_tools.invoke(messages)
messages.append(result)

# Pass the full tool_call dict—not only args—so LangChain returns a ToolMessage
tool_result = multiply.invoke(result.tool_calls[0])
messages.append(tool_result)

final_response = llm_with_tools.invoke(messages)
print(final_response.content)
# "The product of 3 and 1000 is 3000."`}
        />
        <DiagramFrame caption="Why pass the entire tool_call object?">
          <p>
            Invoking with only <code>result.tool_calls[0][&quot;args&quot;]</code> returns the raw number. Passing the
            full call produces a <code>ToolMessage</code> linked via <code>tool_call_id</code>, which the model needs
            to correlate arguments with observations.
          </p>
        </DiagramFrame>
      </Section>

      <Section id="currency" title="Real-world app: live USD ↔ INR conversion">
        <p>
          Exchange rates drift daily; parametric memory invents stale numbers. The course builds two tools on
          ExchangeRate-API: one fetches the factor, one multiplies amount × rate.
        </p>
        <CodeBlock
          title="Fetch rate + convert"
          code={`import json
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
        />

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
          title="Manual loop with injection"
          code={`llm_with_tools = llm.bind_tools([get_conversion_factor, convert])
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
        />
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
        <Callout type="tip">
          You now have all the primitives—bindings, messages, ToolMessages—for{' '}
          <code>create_react_agent</code> and <code>AgentExecutor</code> in the Agents chapter.
        </Callout>
      </Section>

      <DocPager path="/tool-calling" />
    </article>
  )
}