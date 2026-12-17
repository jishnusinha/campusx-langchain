import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

export default function StructuredOutput() {
  return (
    <>
      <DocHero
        kicker="Video 5 · Core Building Blocks"
        title="Structured output in LangChain"
        subtitle="By default, LLMs speak fluent English—not fluent JSON. Structured output constrains responses into predictable shapes so databases, APIs, and agent tools can consume model answers without brittle regex parsing."
        toc={[
          { id: 'what-is', label: 'What is structured output?' },
          { id: 'use-cases', label: 'Three use cases' },
          { id: 'two-paths', label: 'Two approaches' },
          { id: 'how-it-works', label: 'with_structured_output()' },
          { id: 'typeddict', label: 'TypedDict' },
          { id: 'pydantic', label: 'Pydantic' },
          { id: 'json-schema', label: 'JSON Schema' },
          { id: 'which', label: 'When to use which' },
          { id: 'extras', label: 'method parameter & limits' },
        ]}
      />

      <Section id="what-is" title="What is structured output?">
        <p>
          <strong>Unstructured output</strong> is plain text—a bullet Paris itinerary, a paragraph
          summary, a rambling product review. Humans love it; software struggles to parse it reliably
          every time.
        </p>
        <p>
          <strong>Structured output</strong> forces the model to return a well-defined format—usually
          JSON with known keys and types—so your code can do{' '}
          <code>result[&quot;sentiment&quot;]</code> or <code>result.pros</code> without guessing.
        </p>

        <FlowDiagram
          nodes={[
            { label: 'Review text', tone: 'ink' },
            { label: 'Schema (Review)', tone: 'accent' },
            { label: 'Structured LLM', tone: 'warm' },
            { label: 'dict / Pydantic', tone: 'default' },
          ]}
          caption="Schema in → validated object out"
        />
      </Section>

      <Section id="use-cases" title="Three key use cases">
        <FeatureGrid
          items={[
            {
              title: 'Data extraction',
              body: 'Turn resumes or invoices into JSON fields (name, employer, marks) and insert directly into a database or CRM.',
            },
            {
              title: 'Building APIs',
              body: 'Extract topics, pros, cons, and sentiment from long Amazon reviews; serve JSON from Flask or FastAPI.',
            },
            {
              title: 'AI agents & tool calling',
              body: 'Tools need structured arguments—operation=sqrt, number=2—not free-form sentences the runtime cannot execute.',
            },
          ]}
        />
        <p>
          Structured output bridges LLMs and the rest of your stack: models reason in language; your
          systems think in records and types.
        </p>
      </Section>

      <Section id="two-paths" title="Two ways to get structured output">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Model capability</th>
              <th>Approach</th>
              <th>Examples</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Native structured output / tool calling</td>
              <td><code>model.with_structured_output(schema)</code></td>
              <td>GPT-4 family, Claude, Gemini</td>
            </tr>
            <tr>
              <td>No native support</td>
              <td><strong>Output parsers</strong> (next page)</td>
              <td>Many smaller open-source models (e.g. TinyLlama)</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="how-it-works" title="How with_structured_output() works">
        <p>
          Pass a schema describing the shape you want, call{' '}
          <code>model.with_structured_output(schema)</code>, then <code>.invoke(text)</code> as usual.
          LangChain builds instructions so the model fills each field and returns parseable JSON mapped
          to your Python type.
        </p>

        <CodeBlock
          title="End-to-end pattern"
          code={`from typing import Annotated, Literal, Optional, TypedDict
from langchain_openai import ChatOpenAI

class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos", "neg"], "Sentiment of the review"]

model = ChatOpenAI(model="gpt-4o-mini")
structured_model = model.with_structured_output(Review)

review_text = "Great battery life but the camera struggles in low light."
result = structured_model.invoke(review_text)
print(result["summary"], result["sentiment"])`}
        />
      </Section>

      <Section id="typeddict" title="Method 1: TypedDict">
        <p>
          <code>typing.TypedDict</code> declares dictionary keys and value types. It is lightweight and
          Python-native—but provides <strong>type hints only</strong>, not runtime validation. If you
          annotate <code>age: int</code> and the model returns <code>&quot;35&quot;</code>, Python will
          not complain until something else breaks.
        </p>

        <p>Useful typing helpers when extracting with LLMs:</p>
        <ul>
          <li>
            <code>Annotated[type, &quot;description&quot;]</code> — Field instructions the model sees in
            the schema.
          </li>
          <li>
            <code>Optional[list[str]]</code> — Fields that may be missing from the source text.
          </li>
          <li>
            <code>Literal[&quot;pos&quot;, &quot;neg&quot;]</code> — Restrict to allowed enum values.
          </li>
        </ul>

        <CodeBlock
          title="Full Review TypedDict (playlist example)"
          code={`from typing import Annotated, Literal, Optional, TypedDict

class Review(TypedDict):
    key_themes: Annotated[list[str], "Write down all key themes discussed in the review"]
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos", "neg"], "Return sentiment of the review"]
    pros: Annotated[Optional[list[str]], "Write down all the pros inside a list"]
    cons: Annotated[Optional[list[str]], "Write down all the cons inside a list"]
    name: Annotated[Optional[str], "Write the name of the reviewer"]

structured_model = model.with_structured_output(Review)
result = structured_model.invoke(long_review_text)
# result is a plain dict: result["summary"], result["sentiment"]`}
        />
      </Section>

      <Section id="pydantic" title="Method 2: Pydantic">
        <p>
          <strong>Pydantic</strong> (<code>BaseModel</code>) adds runtime validation, defaults,
          constraints, and serialization— the same stack FastAPI uses. Return type is an object with
          dot notation: <code>result.name</code>, <code>result.summary</code>.
        </p>

        <CodeBlock
          title="Review as Pydantic model"
          code={`from typing import Literal, Optional
from pydantic import BaseModel, Field

class Review(BaseModel):
    key_themes: list[str] = Field(description="All key themes discussed in the review")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["pos", "neg"] = Field(description="Sentiment of the review")
    pros: Optional[list[str]] = Field(default=None, description="Pros inside a list")
    cons: Optional[list[str]] = Field(default=None, description="Cons inside a list")
    name: Optional[str] = Field(default=None, description="Name of the reviewer")

structured_model = model.with_structured_output(Review)
result = structured_model.invoke(long_review_text)
print(result.model_dump_json(indent=2))`}
        />

        <FeatureGrid
          items={[
            {
              title: 'Validation & coercion',
              body: 'Invalid types raise clear errors; compatible strings may coerce to int where configured.',
            },
            {
              title: 'Field() constraints',
              body: 'Use gt/lt, regex, EmailStr, and descriptions that guide extraction like Annotated does for TypedDict.',
            },
          ]}
        />
      </Section>

      <Section id="json-schema" title="Method 3: JSON Schema">
        <p>
          When your stack spans languages—Python backend, TypeScript frontend—a plain{' '}
          <strong>JSON Schema</strong> dict is universal. Core keys include <code>title</code>,{' '}
          <code>description</code>, <code>type: &quot;object&quot;</code>, <code>properties</code>, and{' '}
          <code>required</code>. Optional arrays often use <code>type: [&quot;array&quot;, &quot;null&quot;]</code>.
        </p>

        <CodeBlock
          title="JSON Schema definition (sketch)"
          code={`review_schema = {
    "title": "Review",
    "description": "Structured product review extraction",
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "Brief summary"},
        "sentiment": {"type": "string", "enum": ["pos", "neg"]},
        "pros": {"type": ["array", "null"], "items": {"type": "string"}},
    },
    "required": ["summary", "sentiment"],
}

structured_model = model.with_structured_output(review_schema)
result = structured_model.invoke(long_review_text)  # returns dict`}
        />
      </Section>

      <Section id="which" title="When to use which schema style">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Best choice</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Python-only, simple hints, no validation</td>
              <td>TypedDict</td>
            </tr>
            <tr>
              <td>Python-only, validation, defaults, constraints (recommended default)</td>
              <td>Pydantic</td>
            </tr>
            <tr>
              <td>Cross-language or no extra Python libraries</td>
              <td>JSON Schema</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="extras" title="Extra points: method parameter and unsupported models">
        <p>
          <code>with_structured_output(schema, method=...)</code> lets you tune how the model is
          invoked:
        </p>
        <ul>
          <li>
            <code>function_calling</code> — Default for many OpenAI models and agent tool flows.
          </li>
          <li>
            <code>json_mode</code> — Strict JSON mode; often useful with Claude or Gemini depending on
            provider behavior.
          </li>
        </ul>

        <Callout type="warn" title="Unsupported models">
          Calling <code>with_structured_output()</code> on models without native structured output or
          tool calling (for example TinyLlama via Hugging Face) typically raises an error. Use{' '}
          <strong>output parsers</strong> on the next page instead.
        </Callout>
      </Section>

      <DocPager path="/structured-output" />
    </>
  )
}