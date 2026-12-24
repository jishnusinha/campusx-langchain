import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'
import { UnderstandPython } from '../dsa-with-python/components'

export default function StructuredOutput() {
  return (
    <>
      <DocHero
        kicker="Video 5 · Core Building Blocks"
        title="Structured output in LangChain"
        subtitle="By default, LLMs speak fluent English. Structured output constrains responses into predictable shapes so databases, APIs, and agent tools can consume model answers without brittle regex parsing."
        toc={[
          { id: 'what-is', label: 'What is structured output?' },
          { id: 'story', label: 'A review-desk story' },
          { id: 'naive', label: 'Why regex fails' },
          { id: 'use-cases', label: 'Three use cases' },
          { id: 'two-paths', label: 'Two approaches' },
          { id: 'how-it-works', label: 'with_structured_output()' },
          { id: 'typeddict', label: 'TypedDict' },
          { id: 'pydantic', label: 'Pydantic' },
          { id: 'json-schema', label: 'JSON Schema' },
          { id: 'which', label: 'When to use which' },
          { id: 'dry-run', label: 'Dry run' },
          { id: 'extras', label: 'method parameter & limits' },
          { id: 'mistakes', label: 'Misconceptions' },
          { id: 'troubleshoot', label: 'Troubleshooting' },
          { id: 'exercises', label: 'Exercises' },
        ]}
      />

      <Section id="what-is" title="What is structured output?">
        <p>
          <strong>Unstructured output</strong> is plain text: a bullet Paris itinerary, a paragraph
          summary, a rambling product review. Humans love it. Software needs keys, types, and a
          stable shape it can read on every request.
        </p>
        <p>
          <strong>Structured output</strong> asks the model to return a well-defined format, usually
          JSON with known keys and types, so your code can do{' '}
          <code>result[&quot;sentiment&quot;]</code> or <code>result.pros</code> and trust the
          field names.
        </p>
        <p>
          Think of a schema as a form. You hand the model labeled boxes: summary, sentiment, pros,
          cons. The model fills the boxes. LangChain then maps that filled form onto a Python dict
          or a Pydantic object.
        </p>

        <FlowDiagram
          nodes={[
            { label: 'Review text', tone: 'ink' },
            { label: 'Schema (Review)', tone: 'accent' },
            { label: 'Structured LLM', tone: 'warm' },
            { label: 'dict / Pydantic', tone: 'default' },
          ]}
          caption="Arrow 1: raw review enters. Arrow 2: schema tells the model which fields to fill. Arrow 3: the model emits JSON shaped like Review. Arrow 4: LangChain returns a dict or a Pydantic object your code can index."
        />
        <p>
          Read the arrows left to right. The schema is an input to the wrapping step, sitting beside
          the review text. The last box is the Python value you actually use.
        </p>
      </Section>

      <Section id="story" title="Story: the product desk that needed fields">
        <p>
          Picture a small e-commerce team. Every morning, 200 Amazon-style reviews land in a shared
          inbox. A product manager wants a dashboard: sentiment, key themes, pros, cons, and the
          reviewer name when it is present. A teammate pastes each review into ChatGPT and copies
          the reply into a spreadsheet.
        </p>
        <p>
          Day one works. Day two the model writes a lovely paragraph: &quot;Overall this phone is
          excellent, though night photos are noisy.&quot; The spreadsheet column named{' '}
          <code>sentiment</code> stays empty because nobody labeled the paragraph. Day three the
          model returns a markdown table. Day four it returns JSON with the key{' '}
          <code>feeling</code> instead of <code>sentiment</code>. The dashboard code crashes.
        </p>
        <p>
          The team does need language understanding. They also need a record. Structured output is
          the bridge: the model still reads the review, and your program still receives{' '}
          <code>sentiment=&quot;neg&quot;</code> as a field.
        </p>
      </Section>

      <Section id="naive" title="Naive failure: parse the paragraph yourself">
        <p>
          A first attempt looks reasonable. Ask the model for a review analysis, then hunt for
          keywords:
        </p>
        <CodeBlock
          title="Naive extraction (breaks in production)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

reply = model.invoke(review_text).content

sentiment = "pos" if "great" in reply.lower() else "neg"
# "The battery is great, but the camera is disappointing."
# keyword search reports pos, even though the review is mixed-to-negative.

# A slightly fancier attempt:
import json, re
match = re.search(r"\\{.*\\}", reply, re.S)
data = json.loads(match.group())  # fails if the model wrapped JSON in prose`}
          classification="Continuation"
        />
        <p>
          Three things go wrong, in order:
        </p>
        <ol>
          <li>
            The model is free to choose any wording. Your parser is guessing.
          </li>
          <li>
            JSON inside a chatty reply is optional. One extra sentence before the brace, and{' '}
            <code>json.loads</code> raises.
          </li>
          <li>
            Even valid JSON can use the wrong keys or types: <code>age: &quot;35 years&quot;</code>{' '}
            instead of <code>age: 35</code>.
          </li>
        </ol>
        <Callout type="mistake" title="Common mistake">
          Prompting &quot;please reply in JSON&quot; is a hope. Structured output is a contract: you
          declare the schema, and a capable model is steered (often through tool calling) to fill
          that schema.
        </Callout>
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
              body: 'Tools need structured arguments: operation=sqrt, number=2. Free-form sentences cannot be executed by the runtime.',
            },
          ]}
        />
        <p>
          Structured output bridges LLMs and the rest of your stack. Models reason in language.
          Your systems think in records and types.
        </p>
        <p>
          Walk through the API case. A FastAPI route receives a review string. It needs to return{' '}
          <code>{`{"summary": "...", "sentiment": "pos"}`}</code> with HTTP 200. If the model
          returns a paragraph, the route has to invent a parser. If the model returns a{' '}
          <code>Review</code> object, the route returns <code>result.model_dump()</code>.
        </p>
      </Section>

      <Section id="two-paths" title="Two ways to get structured output">
        <p>
          LangChain gives you two families of tools. Choose by asking one question: does this model
          natively support structured output or tool calling?
        </p>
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
        <p>
          Native support means the provider can constrain decoding or emit a tool call whose
          arguments match your schema. Smaller local models often only emit free text. For those,
          you still describe the shape, then parse the text yourself with an output parser.
        </p>
        <Callout type="info" title="Playlist demo">
          The CampusX repo includes <code>with_structured_output_llama.py</code>, which wraps
          TinyLlama and calls <code>with_structured_output(Review)</code>. That path typically
          errors, which is the cue to switch to output parsers.
        </Callout>
      </Section>

      <Section id="how-it-works" title="How with_structured_output() works">
        <p>
          Pass a schema describing the shape you want, call{' '}
          <code>model.with_structured_output(schema)</code>, then <code>.invoke(text)</code> as
          usual. LangChain builds instructions so the model fills each field and returns parseable
          JSON mapped to your Python type.
        </p>
        <p>
          Intuition: <code>with_structured_output</code> returns a <em>new runnable</em>. The
          original <code>model</code> still returns an <code>AIMessage</code>. The wrapped model
          returns the parsed Python value. Keep both handles if you sometimes want raw chat and
          sometimes want records.
        </p>

        <FlowDiagram
          nodes={[
            { label: 'ChatOpenAI', tone: 'ink' },
            { label: 'with_structured_output(Review)', tone: 'accent' },
            { label: 'structured_model', tone: 'warm' },
            { label: 'invoke(review) → dict', tone: 'default' },
          ]}
          caption="Arrow 1–2: wrap the chat model with a schema. Arrow 3: invoke the wrapper. Arrow 4: receive a dict (TypedDict/JSON Schema) or a Pydantic instance."
        />

        <CodeBlock
          title="End-to-end pattern"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from typing import Annotated, Literal, Optional, TypedDict
from langchain_openai import ChatOpenAI

class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[Literal["pos", "neg"], "Sentiment of the review"]

model = ChatOpenAI(model="gpt-4o-mini")
structured_model = model.with_structured_output(Review)

review_text = "Great battery life but the camera struggles in low light."
result = structured_model.invoke(review_text)
print(result["summary"], result["sentiment"])`}
          classification="Standalone — API Required"
        />

        <h3>What each line does</h3>
        <ol>
          <li>
            <code>class Review(TypedDict)</code> declares the form. Each key is a field the model
            must fill.
          </li>
          <li>
            <code>Annotated[str, &quot;A brief summary...&quot;]</code> attaches a description the
            model sees. The type stays <code>str</code>; the string is an instruction.
          </li>
          <li>
            <code>Literal[&quot;pos&quot;, &quot;neg&quot;]</code> closes the set of allowed
            sentiment labels so the model cannot invent <code>&quot;mixed&quot;</code>.
          </li>
          <li>
            <code>ChatOpenAI(model=&quot;gpt-4o-mini&quot;)</code> builds a chat model that supports
            tool calling. Pin the model name so local runs match the tutorial.
          </li>
          <li>
            <code>with_structured_output(Review)</code> returns a runnable whose invoke result is a
            dict with keys <code>summary</code> and <code>sentiment</code>.
          </li>
          <li>
            <code>invoke(review_text)</code> sends the raw review. You do not need a prompt
            template for this one-shot extraction; the schema carries the instructions.
          </li>
          <li>
            <code>result[&quot;summary&quot;]</code> works because TypedDict extraction returns a
            plain <code>dict</code>.
          </li>
        </ol>

        <h3>Intermediate values</h3>
        <p>
          After wrapping, <code>structured_model</code> is still a runnable: it has{' '}
          <code>invoke</code>, <code>batch</code>, and <code>stream</code>. After invoke, a typical
          result looks like:
        </p>
        <CodeBlock
          title="Example return value (wording varies)"
          language="json"
          code={`{
  "summary": "Strong battery life, weak low-light camera.",
  "sentiment": "neg"
}`}
        />
        <p>
          <code>print(result[&quot;summary&quot;], result[&quot;sentiment&quot;])</code> then prints
          two strings. If you accidentally call <code>model.invoke(review_text)</code> on the
          unwrapped chat model, you get an <code>AIMessage</code> and{' '}
          <code>result[&quot;summary&quot;]</code> raises <code>TypeError</code>.
        </p>
        <Callout type="tip" title="Design rationale">
          Field descriptions belong on the schema so every caller gets the same extraction rules.
          Putting those rules only in a one-off prompt makes the next script invent different key
          names.
        </Callout>
      </Section>

      <Section id="typeddict" title="Method 1: TypedDict">
        <p>
          <code>typing.TypedDict</code> declares dictionary keys and value types. It is lightweight
          and Python-native. It provides <strong>type hints only</strong>. Runtime validation is a
          separate job. If you annotate <code>age: int</code> and a value arrives as{' '}
          <code>&quot;35&quot;</code>, Python will not complain until something else breaks.
        </p>
        <p>
          The playlist starts with a tiny TypedDict demo, before any LLM is involved. Read it as a
          warning label:
        </p>
        <CodeBlock
          title="typeddict_demo.py — hints are not checks"
          code={`# Classification: Standalone — Offline
# Install: No external packages required.

from typing import TypedDict

class Person(TypedDict):
    name: str
    age: int

new_person: Person = {"name": "nitish", "age": "35"}
print(new_person)
# {'name': 'nitish', 'age': '35'}
# The annotation said int. The runtime stored a string.`}
          classification="Standalone — Offline"
        />
        <p>
          That is why TypedDict is pleasant for editor autocomplete and still a weak gate for LLM
          output. The model can return a string age and your program will keep going.
        </p>

        <p>Useful typing helpers when extracting with LLMs:</p>
        <ul>
          <li>
            <code>Annotated[type, &quot;description&quot;]</code> — Field instructions the model
            sees in the schema.
          </li>
          <li>
            <code>Optional[list[str]]</code> — Fields that may be missing from the source text.
          </li>
          <li>
            <code>Literal[&quot;pos&quot;, &quot;neg&quot;]</code> — Restrict to allowed enum
            values.
          </li>
        </ul>
        <p>
          Design rationale for each helper: descriptions steer extraction (&quot;write the reviewer
          name&quot;). <code>Optional</code> matches real reviews, which often omit a signature.
          <code>Literal</code> keeps downstream <code>if sentiment == &quot;pos&quot;</code> checks
          honest.
        </p>

        <CodeBlock
          title="Full Review TypedDict (playlist example)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

from typing import Annotated, Literal, Optional, TypedDict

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
          classification="Continuation"
        />

        <h3>Playlist dry run: Samsung Galaxy S24 Ultra review</h3>
        <p>
          The official notebook feeds a long phone review that praises the processor, battery, and
          200MP camera, criticizes weight, bloatware, and price, lists four pros, and ends with
          &quot;Review by Nitish Singh&quot;. After invoke, the notebook prints{' '}
          <code>result[&apos;name&apos;]</code>.
        </p>
        <p>
          Expected shape (values will vary slightly by model run):
        </p>
        <CodeBlock
          title="TypedDict invoke returns a dict"
          language="json"
          code={`{
  "key_themes": ["performance", "camera", "battery", "design", "software", "price"],
  "summary": "A powerful flagship with a standout camera, held back by size, bloatware, and cost.",
  "sentiment": "pos",
  "pros": ["powerful processor", "200MP camera", "battery and fast charging", "S-Pen"],
  "cons": ["heavy for one-handed use", "bloatware", "high price"],
  "name": "Nitish Singh"
}`}
        />
        <p>
          <code>result[&apos;name&apos;]</code> is the string <code>Nitish Singh</code>. Dot
          notation <code>result.name</code> fails here, because a dict has keys, not attributes.
        </p>
        <Callout type="warn" title="Watch the sentiment description">
          The playlist schema comment says &quot;negative, positive or neutral&quot; while{' '}
          <code>Literal[&quot;pos&quot;, &quot;neg&quot;]</code> allows only two labels. The type
          wins. Keep the description aligned with the allowed values so the model is not invited to
          emit <code>neutral</code>.
        </Callout>
      </Section>

      <Section id="pydantic" title="Method 2: Pydantic">
        <p>
          <strong>Pydantic</strong> (<code>BaseModel</code>) adds runtime validation, defaults,
          constraints, and serialization, the same stack FastAPI uses. The return type is an object
          with dot notation: <code>result.name</code>, <code>result.summary</code>.
        </p>
        <p>
          Again the playlist starts with a pure-Python demo, so you can see validation before any
          model call:
        </p>
        <CodeBlock
          title="pydantic_demo.py — coercion, defaults, constraints"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install pydantic

from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = "nitish"
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(
        gt=0,
        lt=10,
        default=5,
        description="A decimal value representing the cgpa of the student",
    )

new_student = {"age": "32", "email": "abc@gmail.com"}
student = Student(**new_student)

print(dict(student)["age"])   # 32  (string coerced to int)
print(student.model_dump_json())`}
          classification="Standalone — Offline"
        />
        <p>
          Read the constructor call slowly. <code>name</code> is missing, so the default{' '}
          <code>&quot;nitish&quot;</code> is used. <code>age</code> arrives as the string{' '}
          <code>&quot;32&quot;</code> and Pydantic coerces it to <code>32</code>.{' '}
          <code>email</code> must look like an email. <code>cgpa</code> is omitted, so the default{' '}
          <code>5</code> applies, and any provided value must satisfy <code>gt=0</code> and{' '}
          <code>lt=10</code>. If you pass <code>cgpa=11</code>, construction raises{' '}
          <code>ValidationError</code>.
        </p>
        <p>
          That is the upgrade over TypedDict: bad data fails at the boundary, with a message that
          names the field.
        </p>

        <CodeBlock
          title="Review as Pydantic model"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install pydantic

from typing import Literal, Optional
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
          classification="Continuation"
        />
        <UnderstandPython decoderId="list-str" repoId="structured-output">
          Review is a Pydantic model. Field descriptions become schema metadata. A type hint alone
          would not reject an out-of-range rating; BaseModel validation does.
        </UnderstandPython>

        <h3>Line-by-line</h3>
        <ol>
          <li>
            <code>Field(description=...)</code> is the Pydantic twin of{' '}
            <code>Annotated[..., &quot;...&quot;]</code>. The model reads those descriptions.
          </li>
          <li>
            <code>default=None</code> on optional fields lets a review without a signature still
            validate. Without a default, a missing <code>name</code> is an error.
          </li>
          <li>
            <code>with_structured_output(Review)</code> now returns a <code>Review</code> instance.
          </li>
          <li>
            <code>result.model_dump_json(indent=2)</code> serializes the object to a pretty JSON
            string for logs or API responses. Use <code>result.model_dump()</code> when you want a
            dict.
          </li>
        </ol>
        <p>
          Intermediate value: <code>result</code> prints as{' '}
          <code>Review(key_themes=[...], summary=&apos;...&apos;, sentiment=&apos;pos&apos;, ...)</code>.
          Access <code>result.name</code>. Calling <code>result[&quot;name&quot;]</code> fails
          unless you dump to a dict first.
        </p>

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
        <Callout type="practice" title="Industry practice">
          Prefer Pydantic as the default schema in Python services. FastAPI already speaks
          Pydantic, so the same <code>Review</code> class can validate LLM output and document the
          HTTP response.
        </Callout>
      </Section>

      <Section id="json-schema" title="Method 3: JSON Schema">
        <p>
          When your stack spans languages, Python backend, TypeScript frontend, a plain{' '}
          <strong>JSON Schema</strong> dict is universal. Core keys include <code>title</code>,{' '}
          <code>description</code>, <code>type: &quot;object&quot;</code>, <code>properties</code>,
          and <code>required</code>. Optional arrays often use{' '}
          <code>type: [&quot;array&quot;, &quot;null&quot;]</code>.
        </p>
        <p>
          JSON Schema is the lingua franca underneath the other two methods. Pydantic can emit it
          with <code>Review.model_json_schema()</code>. Writing it by hand is useful when the
          schema already lives in a config file or another language.
        </p>

        <CodeBlock
          title="JSON Schema definition (sketch)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

review_schema = {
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
          classification="Continuation"
        />

        <h3>Full playlist schema</h3>
        <p>
          The CampusX JSON demo expands the same Review form. Study the optional fields: pros,
          cons, and name allow <code>null</code>, and only <code>key_themes</code>,{' '}
          <code>summary</code>, and <code>sentiment</code> are required.
        </p>
        <CodeBlock
          title="with_structured_output_json.py schema"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

json_schema = {
  "title": "Review",
  "type": "object",
  "properties": {
    "key_themes": {
      "type": "array",
      "items": {"type": "string"},
      "description": "Write down all the key themes discussed in the review in a list"
    },
    "summary": {
      "type": "string",
      "description": "A brief summary of the review"
    },
    "sentiment": {
      "type": "string",
      "enum": ["pos", "neg"],
      "description": "Return sentiment of the review"
    },
    "pros": {
      "type": ["array", "null"],
      "items": {"type": "string"},
      "description": "Write down all the pros inside a list"
    },
    "cons": {
      "type": ["array", "null"],
      "items": {"type": "string"},
      "description": "Write down all the cons inside a list"
    },
    "name": {
      "type": ["string", "null"],
      "description": "Write the name of the reviewer"
    }
  },
  "required": ["key_themes", "summary", "sentiment"]
}

structured_model = model.with_structured_output(json_schema)
result = structured_model.invoke(long_review_text)
print(result)  # dict, same access pattern as TypedDict`}
          classification="Continuation"
        />
        <p>
          Parameter rationale: <code>enum</code> is JSON Schema&apos;s version of{' '}
          <code>Literal</code>. <code>items</code> declares the type of each list element.{' '}
          <code>required</code> lists keys the object must contain. Optional keys may be omitted or
          set to <code>null</code> when the type union includes <code>&quot;null&quot;</code>.
        </p>
        <Callout type="mistake" title="Invalid sketch schema">
          A teaching file sometimes writes <code>&quot;name&quot;: &quot;string&quot;</code> inside{' '}
          <code>properties</code>. JSON Schema expects an object:{' '}
          <code>&quot;name&quot;: {`{"type": "string"}`}</code>. Providers reject the shorthand.
        </Callout>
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
        <p>
          A practical rule: start with Pydantic in Python services. Switch to TypedDict when you
          want a tiny script and will validate later. Switch to JSON Schema when a non-Python
          teammate owns the contract, or when the schema is loaded from disk.
        </p>
        <p>
          Return-type reminder, because this trips people in the first hour:
        </p>
        <ul>
          <li>TypedDict schema → <code>dict</code> → <code>result[&quot;summary&quot;]</code></li>
          <li>Pydantic schema → model instance → <code>result.summary</code></li>
          <li>JSON Schema dict → <code>dict</code> → <code>result[&quot;summary&quot;]</code></li>
        </ul>
      </Section>

      <Section id="dry-run" title="Dry run: one short review, three schemas">
        <p>
          Input text: <em>Great battery life but the camera struggles in low light.</em>
        </p>
        <ol>
          <li>
            Build <code>structured_model = model.with_structured_output(Review)</code>. Nothing is
            sent to the API yet. You only created a wrapper.
          </li>
          <li>
            Call <code>structured_model.invoke(review_text)</code>. LangChain converts{' '}
            <code>Review</code> into a provider schema, asks the model to fill it, and parses the
            reply.
          </li>
          <li>
            If <code>Review</code> is a TypedDict, you receive a dict. A plausible value is{' '}
            <code>{`{"summary": "Good battery, weak low-light camera.", "sentiment": "neg"}`}</code>.
          </li>
          <li>
            If <code>Review</code> is Pydantic, you receive{' '}
            <code>Review(summary=&apos;...&apos;, sentiment=&apos;neg&apos;)</code>.{' '}
            <code>result.sentiment == &quot;neg&quot;</code> is True.
          </li>
          <li>
            Your dashboard code can now branch: negative reviews go to a support queue; positive
            reviews go to a highlights feed. That branch needs a stable field, which is the whole
            point of this page.
          </li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: 'invoke(text)', tone: 'ink' },
            { label: 'provider fills schema', tone: 'accent' },
            { label: 'parse + map types', tone: 'warm' },
            { label: 'dict or Review', tone: 'default' },
          ]}
          caption="Arrow 1: your Python call. Arrow 2: the model is constrained to the schema. Arrow 3: LangChain parses the payload. Arrow 4: your code reads fields."
        />
      </Section>

      <Section id="extras" title="Extra points: method parameter and unsupported models">
        <p>
          <code>with_structured_output(schema, method=...)</code> lets you tune how the model is
          invoked:
        </p>
        <ul>
          <li>
            <code>function_calling</code> — Default for many OpenAI models and agent tool flows.
            The schema is registered like a tool; the model returns arguments that match it.
          </li>
          <li>
            <code>json_mode</code> — Asks the provider for a JSON object. Useful when a model
            supports JSON mode and you want a raw object. You still need a schema so keys stay
            predictable.
          </li>
        </ul>
        <p>
          Design rationale: leave <code>method</code> unset until a provider errors. When OpenAI
          tool calling works, <code>function_calling</code> usually gives tighter adherence to
          nested fields. If a model supports JSON mode more reliably than tools, try{' '}
          <code>json_mode</code> and inspect a few real outputs.
        </p>

        <CodeBlock
          title="TinyLlama path from the playlist (expected to fail)"
          code={`# Classification: Expected Failure
# Setup: Review comes from the Pydantic lesson above. This call is expected to fail.
# Install:
# python -m pip install langchain-huggingface pydantic
# Requires: Hugging Face credentials if the endpoint is remote.

from typing import Optional
from pydantic import BaseModel, Field
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

class Review(BaseModel):
    name: Optional[str] = Field(default=None, description="Name of the reviewer")

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)
model = ChatHuggingFace(llm=llm)
structured_model = model.with_structured_output(Review)  # typically raises
# Next page: keep this model, add an output parser instead.`}
          classification="Expected Failure"
        />

        <Callout type="warn" title="Unsupported models">
          Calling <code>with_structured_output()</code> on models without native structured output
          or tool calling (for example TinyLlama via Hugging Face) typically raises an error. Use{' '}
          <strong>output parsers</strong> on the next page instead.
        </Callout>
      </Section>

      <Section id="mistakes" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;TypedDict validates the model reply.&quot;</strong> TypedDict is a hint
            for humans and type checkers. Pydantic validates at runtime.
          </li>
          <li>
            <strong>&quot;with_structured_output works on every chat model.&quot;</strong> It needs
            native structured output or tool calling. TinyLlama is the playlist counterexample.
          </li>
          <li>
            <strong>&quot;The wrapped model still returns AIMessage.&quot;</strong> After wrapping,
            invoke returns a dict or a Pydantic object. Use the unwrapped model when you want the
            message.
          </li>
          <li>
            <strong>&quot;Optional means the model may invent any type.&quot;</strong> Optional
            means the field may be missing or null. When present, it still has a type.
          </li>
          <li>
            <strong>&quot;JSON Schema is only for JavaScript.&quot;</strong> LangChain accepts a
            JSON Schema dict directly, and Pydantic can generate one for you.
          </li>
        </ul>
      </Section>

      <Section id="troubleshoot" title="Troubleshooting">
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
                <code>with_structured_output</code> raises immediately
              </td>
              <td>Model lacks tool calling / structured output</td>
              <td>Switch to a capable model, or use output parsers</td>
            </tr>
            <tr>
              <td>
                <code>result.summary</code> raises <code>AttributeError</code>
              </td>
              <td>Schema was TypedDict or JSON Schema, so result is a dict</td>
              <td>
                Use <code>result[&quot;summary&quot;]</code>, or switch to Pydantic
              </td>
            </tr>
            <tr>
              <td>
                <code>ValidationError</code> on a Pydantic schema
              </td>
              <td>Model returned a value outside <code>Literal</code> or wrong type</td>
              <td>Tighten field descriptions; retry; log the raw payload</td>
            </tr>
            <tr>
              <td>Reviewer name is hallucinated</td>
              <td>Field is required, so the model fills something</td>
              <td>
                Mark <code>name</code> optional with default <code>None</code>
              </td>
            </tr>
            <tr>
              <td>Sentiment comes back as &quot;positive&quot;</td>
              <td>
                Schema allows only <code>pos</code> / <code>neg</code>, description is vague
              </td>
              <td>Align description with the Literal values</td>
            </tr>
            <tr>
              <td>Auth or model-not-found errors</td>
              <td>Missing API key or stale model id</td>
              <td>
                Load <code>.env</code>, confirm <code>OPENAI_API_KEY</code>, pin a current model
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Predict the return type">
          You call <code>model.with_structured_output(Review)</code> where <code>Review</code> is a
          TypedDict, then <code>result = structured_model.invoke(text)</code>. What is{' '}
          <code>type(result)</code>? How do you read the summary?
        </Callout>
        <p>
          <strong>Solution.</strong> <code>type(result)</code> is <code>dict</code>. Read{' '}
          <code>result[&quot;summary&quot;]</code>. Dot notation belongs to the Pydantic path.
        </p>

        <Callout type="exercise" title="Exercise 2 — Make the reviewer name optional">
          A Pydantic <code>Review</code> currently requires <code>name: str</code>. Many reviews
          have no signature, and the model invents a person. Change the field so a missing name
          becomes <code>None</code>.
        </Callout>
        <CodeBlock
          title="Solution 2"
          code={`# Classification: Illustrative Excerpt
# Setup: this excerpt continues the Review model from the Pydantic lesson.
# Install:
# python -m pip install pydantic

from typing import Optional
from pydantic import BaseModel, Field

class Review(BaseModel):
    name: Optional[str] = Field(default=None, description="Name of the reviewer")`}
          classification="Illustrative Excerpt"
        />

        <Callout type="exercise" title="Exercise 3 — Catch a TinyLlama failure">
          You wrap TinyLlama with <code>with_structured_output(Review)</code> and the call errors.
          What should you do next in this playlist, and why?
        </Callout>
        <p>
          <strong>Solution.</strong> Keep the smaller model if you must, and move to output
          parsers: prompt the model to emit JSON, then parse with{' '}
          <code>PydanticOutputParser</code> or <code>StructuredOutputParser</code>. Native
          structured output is unavailable, so the parser becomes the contract enforcer.
        </p>

        <Callout type="exercise" title="Exercise 4 — Write a JSON Schema for a movie rating">
          Require <code>title</code> (string) and <code>score</code> (integer). Allow optional{' '}
          <code>tags</code> as a list of strings or null. Then state the Python type of{' '}
          <code>invoke</code>&apos;s return value.
        </Callout>
        <CodeBlock
          title="Solution 4"
          code={`# Classification: Standalone — Offline
# Install: No external packages required.

movie_schema = {
    "title": "MovieRating",
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "score": {"type": "integer"},
        "tags": {"type": ["array", "null"], "items": {"type": "string"}},
    },
    "required": ["title", "score"],
}
# with_structured_output(movie_schema).invoke(...) returns a dict`}
          classification="Standalone — Offline"
        />

        <Callout type="tip" title="Next in the playlist">
          Output parsers solve the same shape problem when the model cannot honor a schema on its
          own. You will also meet <code>StrOutputParser</code>, which simply unwraps message
          content so chains can pass plain strings forward.
        </Callout>
      </Section>

      <DocPager path="/structured-output" />
    </>
  )
}
