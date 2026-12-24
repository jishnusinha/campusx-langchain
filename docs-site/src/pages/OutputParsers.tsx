import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

export default function OutputParsers() {
  return (
    <>
      <DocHero
        kicker="Video 6 · Core Building Blocks"
        title="Output parsers in LangChain"
        subtitle="When native structured output is unavailable, or you want one parsing layer for every provider, output parsers turn raw model text into strings, JSON, field-scoped dicts, or validated Pydantic objects inside LCEL chains."
        toc={[
          { id: 'recap', label: 'Why parsers?' },
          { id: 'story', label: 'Report-then-summary story' },
          { id: 'naive', label: 'Manual .content glue' },
          { id: 'what-are', label: 'What are output parsers?' },
          { id: 'str', label: 'StrOutputParser' },
          { id: 'json', label: 'JsonOutputParser' },
          { id: 'structured', label: 'StructuredOutputParser' },
          { id: 'pydantic', label: 'PydanticOutputParser' },
          { id: 'dry-run', label: 'Dry runs' },
          { id: 'comparison', label: 'Comparison table' },
          { id: 'more', label: 'Other parsers' },
          { id: 'mistakes', label: 'Misconceptions' },
          { id: 'troubleshoot', label: 'Troubleshooting' },
          { id: 'exercises', label: 'Exercises' },
        ]}
      />

      <Section id="recap" title="Recap: why output parsers?">
        <p>
          LLMs return unstructured text by default. Chat models wrap that text in an{' '}
          <code>AIMessage</code> with metadata. Databases and typed APIs want strings, dicts, or
          objects. Something has to convert the model reply into the type the next step expects.
        </p>
        <p>From the structured-output video, models fall into two buckets:</p>
        <ul>
          <li>
            <strong>Native structured output</strong> — GPT, Claude, Gemini. Prefer{' '}
            <code>with_structured_output()</code> when it fits.
          </li>
          <li>
            <strong>No native support</strong> — Many smaller open-source models. Use output
            parsers, usually paired with format instructions in the prompt.
          </li>
        </ul>
        <Callout type="info" title="Works everywhere">
          Output parsers integrate with <em>both</em> model types. Even with GPT you may still pipe{' '}
          <code>StrOutputParser</code> in multi-step chains for clean string handoff between stages.
        </Callout>
        <p>
          Intuition: a parser is a translator sitting after the model. The model speaks messages.
          Your next prompt, your API, or your validator speaks a simpler type. The parser performs
          that conversion in one reusable object you can drop into a pipe.
        </p>
      </Section>

      <Section id="story" title="Story: two calls, one forgotten .content">
        <p>
          A research assistant should write a detailed report on black holes, then compress that
          report into five lines. That is two model calls. The second prompt needs the first
          report as plain text.
        </p>
        <p>
          On a whiteboard the flow is obvious: topic → report → summary. In code, the first call
          returns a message object. If you pass that object into the second prompt, the template
          tries to format a message where it expected a string. The playlist starts with this exact
          friction, then introduces parsers so the two calls can become one chain.
        </p>
      </Section>

      <Section id="naive" title="Naive failure: extract .content by hand">
        <p>
          The first CampusX parser notebook uses Gemma through Hugging Face and wires the two
          steps manually. This is the honest baseline. It works, and it does not scale.
        </p>
        <CodeBlock
          title="stroutputparser.py — manual handoff"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import PromptTemplate

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)
template2 = PromptTemplate(
    template="Write a 5 line summary on the following text.\\n{text}",
    input_variables=["text"],
)

prompt1 = template1.invoke({"topic": "black hole"})
result = model.invoke(prompt1)

prompt2 = template2.invoke({"text": result.content})
result1 = model.invoke(prompt2)

print(result1.content)`}
          classification="Continuation"
        />
        <h3>What each value is</h3>
        <ol>
          <li>
            <code>template1.invoke({`{"topic": "black hole"}`})</code> returns a prompt value, the
            filled string &quot;Write a detailed report on black hole&quot;.
          </li>
          <li>
            <code>model.invoke(prompt1)</code> returns an <code>AIMessage</code>. The report lives
            in <code>result.content</code>. Token usage lives in metadata.
          </li>
          <li>
            <code>result.content</code> is the string you must remember to extract. Forgetting it
            is the classic bug.
          </li>
          <li>
            <code>template2.invoke({`{"text": result.content}`})</code> fills the summary prompt.
          </li>
          <li>
            <code>result1.content</code> is the five-line summary you print.
          </li>
        </ol>
        <p>
          Add a third step, a retry, or a second provider, and these manual extracts multiply.
          Chains want every stage to accept the previous stage&apos;s output directly. Parsers make
          that possible.
        </p>
        <Callout type="mistake" title="Watch the newline">
          The original notebook writes <code>/n</code> in the second template. That is a slash and
          the letter n, so the model sees a literal <code>/n</code>. Use <code>\n</code> when you
          want a real line break.
        </Callout>
      </Section>

      <Section id="what-are" title="What are output parsers?">
        <p>
          Output parsers are LangChain classes that convert model responses into predictable Python
          types, improving consistency, validation, and chain composition.
        </p>
        <p>
          Progressive complexity on this page: first unwrap a string, then demand JSON, then demand
          named JSON keys, then demand typed and validated fields.
        </p>
        <p>This page focuses on the four parsers covered in depth in the playlist:</p>
        <ol>
          <li><code>StrOutputParser</code></li>
          <li><code>JsonOutputParser</code></li>
          <li><code>StructuredOutputParser</code></li>
          <li><code>PydanticOutputParser</code></li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: 'Prompt', tone: 'ink' },
            { label: 'Model → AIMessage', tone: 'accent' },
            { label: 'Parser', tone: 'warm' },
            { label: 'str / dict / object', tone: 'default' },
          ]}
          caption="Arrow 1: filled prompt enters the model. Arrow 2: the model returns a message. Arrow 3: the parser reads that message. Arrow 4: the chain continues with a plain Python value."
        />
      </Section>

      <Section id="str" title="StrOutputParser">
        <p>
          The simplest parser: given a message object (content plus metadata like token usage),
          return <strong>only the string content</strong>. You could write{' '}
          <code>result.content</code> yourself. The parser shines inside pipelines, where the next
          stage is another prompt that expects a string or a dict of strings.
        </p>
        <p>
          Demo scenario: generate a long report on &quot;black hole,&quot; then summarize that
          report in five lines. Two LLM calls, chained, with no manual extraction between steps.
        </p>

        <FlowDiagram
          nodes={[
            { label: 'template₁', tone: 'ink' },
            { label: 'model', tone: 'accent' },
            { label: 'StrParser', tone: 'warm' },
            { label: 'template₂', tone: 'ink' },
            { label: 'model', tone: 'accent' },
            { label: 'StrParser', tone: 'default' },
          ]}
          caption="Each arrow is a type change: dict → prompt value → AIMessage → str → prompt value → AIMessage → str. The parsers exist so template₂ receives a string."
        />

        <CodeBlock
          title="Multi-step chain with StrOutputParser"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-core langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

template1 = PromptTemplate.from_template(
    "Write a detailed report about {topic}."
)
template2 = PromptTemplate.from_template(
    "Summarize the following report in exactly 5 lines:\\n\\n{report}"
)

chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({"topic": "black hole"})
print(result)`}
          classification="Standalone — API Required"
        />

        <h3>Pipe stages and return types</h3>
        <ol>
          <li>
            <code>template1</code> receives <code>{`{"topic": "black hole"}`}</code> and returns a
            prompt value.
          </li>
          <li>
            <code>model</code> receives that prompt and returns an <code>AIMessage</code> whose{' '}
            <code>content</code> is the long report.
          </li>
          <li>
            <code>parser</code> receives the <code>AIMessage</code> and returns the report{' '}
            <code>str</code>.
          </li>
          <li>
            <code>template2</code> receives that string. Because the template has one input
            variable, LCEL maps the bare string onto <code>{'{report}'}</code> (or{' '}
            <code>{'{text}'}</code> in the playlist notebook).
          </li>
          <li>
            The second <code>model</code> returns another <code>AIMessage</code>, the summary.
          </li>
          <li>
            The second <code>parser</code> returns the summary string. That string is{' '}
            <code>result</code>.
          </li>
        </ol>
        <p>
          The playlist LCEL file names the second placeholder <code>{'{text}'}</code> and builds
          the same pipe: <code>template1 | model | parser | template2 | model | parser</code>.
        </p>
        <Callout type="tip" title="Why the middle parser exists">
          Without the first <code>StrOutputParser</code>, <code>template2</code> would receive an{' '}
          <code>AIMessage</code>. Prompt templates format strings and dicts. A message object is
          the wrong type, so the chain breaks at the handoff.
        </Callout>
      </Section>

      <Section id="json" title="JsonOutputParser">
        <p>
          <code>JsonOutputParser</code> asks the model to answer as a JSON object. The parser
          returns a Python <code>dict</code>. The usual pattern injects format instructions via{' '}
          <code>partial_variables</code> because they are known at build time. The user does not
          supply them at invoke time.
        </p>
        <p>
          <code>get_format_instructions()</code> returns a string that tells the model to emit
          JSON. You could paste that string into the template yourself. Partial variables keep the
          instruction next to the parser that will consume the reply, so the two cannot drift.
        </p>

        <CodeBlock
          title="JsonOutputParser + get_format_instructions()"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()

template = PromptTemplate(
    template="Give the name, age, and city of a fictional person.\\n{format_instructions}",
    input_variables=[],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = template | model | parser
result = chain.invoke({})
print(result)  # e.g. {"name": "...", "age": 28, "city": "..."}`}
          classification="Continuation"
        />

        <h3>Playlist variant: five facts about a topic</h3>
        <p>
          The official notebook uses Gemma and asks for five facts. The placeholder is named{' '}
          <code>{'{format_instruction}'}</code> (singular). Either spelling works if the template
          and the partial variable match.
        </p>
        <CodeBlock
          title="jsonoutputparser.py"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()

template = PromptTemplate(
    template="Give me 5 facts about {topic}\\n{format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template | model | parser
result = chain.invoke({"topic": "black hole"})
print(result)`}
          classification="Continuation"
        />

        <h3>What the stages return</h3>
        <ol>
          <li>
            <code>parser.get_format_instructions()</code> is a string, computed once when the
            template is built.
          </li>
          <li>
            <code>chain.invoke({`{"topic": "black hole"}`})</code> fills <code>topic</code>.{' '}
            <code>format_instruction</code> is already filled by the partial.
          </li>
          <li>
            The model returns an <code>AIMessage</code> whose content should be JSON text.
          </li>
          <li>
            The parser runs <code>json.loads</code> (plus a little cleanup for markdown fences) and
            returns a <code>dict</code> or a list, depending on the JSON root.
          </li>
        </ol>

        <Callout type="warn" title="No schema enforcement">
          <code>JsonOutputParser</code> asks for JSON and cannot guarantee key names. You might
          request five facts and get a nested <code>facts_about_black_holes</code> list instead of{' '}
          <code>fact_1</code>, <code>fact_2</code>, …. Use <code>StructuredOutputParser</code> or{' '}
          <code>PydanticOutputParser</code> when keys matter.
        </Callout>
        <p>
          Parameter rationale for <code>input_variables=[]</code> in the first snippet: every
          placeholder is partial, so invoke receives an empty dict. As soon as the user supplies{' '}
          <code>topic</code>, that name belongs in <code>input_variables</code>.
        </p>
      </Section>

      <Section id="structured" title="StructuredOutputParser">
        <p>
          <code>StructuredOutputParser</code> builds instructions from a list of{' '}
          <code>ResponseSchema</code> objects (name + description) so the model knows which keys to
          populate. That fixes <code>JsonOutputParser</code>&apos;s shape problem: the keys are
          part of the contract.
        </p>
        <p>
          <strong>Import note:</strong> it lives in <code>langchain.output_parsers</code> (umbrella
          package). <code>langchain_core.output_parsers</code> is the wrong path for this class.
        </p>
        <p>
          Intuition: you are handing the model a labeled answer sheet. <code>fact_1</code>,{' '}
          <code>fact_2</code>, and <code>fact_3</code> are the blank lines. The description on each{' '}
          <code>ResponseSchema</code> is the instruction written beside the blank.
        </p>

        <CodeBlock
          title="Three named facts about a topic"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain langchain-core

from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langchain_core.prompts import PromptTemplate

schema = [
    ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]
parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="Give 3 facts about {topic}.\\n{format_instructions}",
    input_variables=["topic"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = template | model | parser
result = chain.invoke({"topic": "black hole"})
print(result["fact_1"])`}
          classification="Continuation"
        />

        <h3>Line-by-line</h3>
        <ol>
          <li>
            Each <code>ResponseSchema</code> is a name plus a description. Names become dict keys.
          </li>
          <li>
            <code>from_response_schemas(schema)</code> builds a parser that knows those names and
            can emit matching format instructions.
          </li>
          <li>
            The template still needs <code>{'{format_instructions}'}</code>. Without that
            placeholder, the model never sees the required keys.
          </li>
          <li>
            After invoke, <code>result</code> is a dict. <code>result[&quot;fact_1&quot;]</code> is
            a string fact.
          </li>
        </ol>
        <p>
          A successful dry-run value looks like:
        </p>
        <CodeBlock
          title="Example dict"
          language="json"
          code={`{
  "fact_1": "A black hole's gravity is so strong that light cannot escape past the event horizon.",
  "fact_2": "Stellar black holes form when massive stars collapse.",
  "fact_3": "Sagittarius A* is the black hole at the center of the Milky Way."
}`}
        />
        <p>
          Limitation: still <strong>no strict validation</strong>. If you expect{' '}
          <code>age: int</code> and the model returns <code>&quot;35 years&quot;</code>, the parser
          accepts the string. Field names are guided. Field types are not enforced.
        </p>
        <Callout type="info" title="Playlist prompt wording">
          The notebook says &quot;Give 3 fact about {'{topic}'}&quot;. The grammar is informal. The
          important pieces are the topic placeholder and the format-instruction placeholder.
        </Callout>
      </Section>

      <Section id="pydantic" title="PydanticOutputParser">
        <p>
          <code>PydanticOutputParser</code> combines schema instructions with Pydantic{' '}
          <code>BaseModel</code> validation: type safety, constraints like <code>gt=18</code>, and
          clean chain integration via <code>langchain_core.output_parsers</code>.
        </p>
        <p>
          This is the parser to reach for when a downstream function will do{' '}
          <code>person.age + 1</code>. If age arrives as <code>&quot;twenty&quot;</code>, you want
          a loud error at parse time.
        </p>

        <CodeBlock
          title="Person model with age constraint"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core pydantic

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the person")
    city: str = Field(description="City the person belongs to")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template=(
        "Generate the name, age, and city of a fictional {place} person.\\n"
        "{format_instructions}"
    ),
    input_variables=["place"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = template | model | parser
person = chain.invoke({"place": "Sri Lankan"})
print(person.name, person.age)`}
          classification="Continuation"
        />

        <h3>Why each parameter exists</h3>
        <ul>
          <li>
            <code>pydantic_object=Person</code> tells the parser which class to construct and which
            JSON schema to describe in the format instructions.
          </li>
          <li>
            <code>gt=18</code> is a business rule: the fictional person must be an adult. The
            parser enforces it after JSON decoding.
          </li>
          <li>
            <code>{'{place}'}</code> stays an invoke-time input so the same chain can generate a
            Sri Lankan person today and a Chilean person tomorrow.
          </li>
          <li>
            The playlist passes <code>&quot;sri lankan&quot;</code>. Capitalization is up to you;
            the model treats it as a nationality cue.
          </li>
        </ul>
        <p>
          Intermediate values: the model still returns an <code>AIMessage</code>. The parser
          extracts JSON, validates it against <code>Person</code>, and returns a{' '}
          <code>Person</code> instance. <code>person.name</code> and <code>person.age</code> work.{' '}
          <code>person[&quot;name&quot;]</code> does not.
        </p>
        <p>
          If the model returns <code>age: 16</code>, Pydantic raises because of <code>gt=18</code>.
          That failure is useful. You can retry, or you can log the bad payload. Silent acceptance
          would ship a broken record.
        </p>
      </Section>

      <Section id="dry-run" title="Dry runs">
        <h3>Dry run A — StrOutputParser chain</h3>
        <p>
          Invoke with <code>{`{"topic": "black hole"}`}</code>.
        </p>
        <ol>
          <li>template1 → &quot;Write a detailed report about black hole.&quot;</li>
          <li>model → AIMessage(content=&quot;Black holes are regions of spacetime...&quot;)</li>
          <li>parser → the long report string</li>
          <li>template2 → &quot;Summarize the following report in exactly 5 lines: ...&quot;</li>
          <li>model → AIMessage with five lines</li>
          <li>parser → five-line string, which is what <code>print(result)</code> shows</li>
        </ol>

        <h3>Dry run B — JsonOutputParser with flexible keys</h3>
        <p>
          You asked for five facts. The model returns:
        </p>
        <CodeBlock
          language="json"
          code={`{"facts_about_black_holes": ["...", "...", "...", "...", "..."]}`}
        />
        <p>
          The parser succeeds, because the text is valid JSON. Your later code{' '}
          <code>result[&quot;fact_1&quot;]</code> then raises <code>KeyError</code>. JSON validity
          and schema agreement are different checks.
        </p>

        <h3>Dry run C — PydanticOutputParser</h3>
        <p>
          Invoke with <code>{`{"place": "Sri Lankan"}`}</code>. A valid parse returns something
          like <code>Person(name=&apos;Amina Perera&apos;, age=29, city=&apos;Kandy&apos;)</code>.
          If the JSON says <code>&quot;age&quot;: &quot;29&quot;</code>, Pydantic may coerce the
          string to int 29. If it says <code>&quot;age&quot;: 12</code>, validation fails.
        </p>
      </Section>

      <Section id="comparison" title="Quick comparison">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Parser</th>
              <th>Import module</th>
              <th>Output</th>
              <th>Enforces schema?</th>
              <th>Validation?</th>
              <th>Primary use</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>StrOutputParser</td>
              <td>langchain_core.output_parsers</td>
              <td><code>str</code></td>
              <td>No</td>
              <td>No</td>
              <td>Multi-step LCEL chains</td>
            </tr>
            <tr>
              <td>JsonOutputParser</td>
              <td>langchain_core.output_parsers</td>
              <td><code>dict</code></td>
              <td>No</td>
              <td>No</td>
              <td>Quick JSON when keys are flexible</td>
            </tr>
            <tr>
              <td>StructuredOutputParser</td>
              <td>langchain.output_parsers</td>
              <td><code>dict</code></td>
              <td>Yes (by field names)</td>
              <td>No</td>
              <td>Fixed keys, open-source models</td>
            </tr>
            <tr>
              <td>PydanticOutputParser</td>
              <td>langchain_core.output_parsers</td>
              <td>Pydantic model</td>
              <td>Yes</td>
              <td>Yes</td>
              <td>Production extraction with types</td>
            </tr>
          </tbody>
        </table>
        <p>
          How to read the table as a decision: need a string for the next prompt → Str. Need JSON
          and you will tolerate key drift → Json. Need fixed keys on a weaker model → Structured.
          Need types and constraints → Pydantic. Need native enforcement on GPT/Claude/Gemini →
          go back to <code>with_structured_output</code>, and still use Str in multi-step pipes.
        </p>
      </Section>

      <Section id="more" title="Other built-in parsers">
        <p>
          LangChain also ships parsers for CSV, lists, Markdown, XML, enums, datetimes, and{' '}
          <code>OutputFixingParser</code> (retry when parsing fails). Reach for them when your
          downstream system expects a specific serialization, such as a comma-separated row or an
          XML fragment.
        </p>
        <p>
          <code>OutputFixingParser</code> wraps another parser. If the first parse fails, it sends
          the error and the bad text back to a model and asks for a repair. That costs an extra
          call, and it is useful when occasional malformed JSON would otherwise crash a batch job.
        </p>

        <FeatureGrid
          items={[
            {
              title: 'Decision guide',
              body: 'Top-tier API model + you own the schema? Start with with_structured_output(). Smaller HF model? Prompt + PydanticOutputParser or StructuredOutputParser.',
            },
            {
              title: 'Chain hygiene',
              body: 'Always thread format_instructions through partial_variables so users only pass business inputs like topic or place at invoke time.',
            },
          ]}
        />

        <Callout type="tip" title="Next in the playlist">
          The <strong>Chains</strong> page extends these pipes into sequential, parallel, and
          conditional workflows: the orchestration layer that ties Models, Prompts, and parsers
          together.
        </Callout>
      </Section>

      <Section id="mistakes" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;Parsers make the model smarter.&quot;</strong> Parsers translate and
            check. The prompt and the model still have to produce the right text.
          </li>
          <li>
            <strong>&quot;JsonOutputParser guarantees my keys.&quot;</strong> It guarantees JSON.
            Keys need Structured or Pydantic parsers, or native structured output.
          </li>
          <li>
            <strong>&quot;I can skip format instructions if the user prompt says JSON.&quot;</strong>{' '}
            The parser&apos;s instructions include the exact schema the parser expects. Keep them
            in the template.
          </li>
          <li>
            <strong>&quot;StructuredOutputParser lives in langchain_core.&quot;</strong> Import it
            from <code>langchain.output_parsers</code>.
          </li>
          <li>
            <strong>&quot;StrOutputParser is only for weak models.&quot;</strong> GPT chains still
            need it whenever the next prompt wants a string.
          </li>
          <li>
            <strong>&quot;partial_variables are user inputs.&quot;</strong> They are filled at
            template construction. Invoke should only receive business fields.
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
              <td>Second prompt receives a message object</td>
              <td>Missing <code>StrOutputParser</code> between model and prompt</td>
              <td>
                Use <code>prompt | model | parser | next_prompt</code>
              </td>
            </tr>
            <tr>
              <td>
                <code>OutputParserException</code> / JSON decode error
              </td>
              <td>Model wrapped JSON in prose or markdown</td>
              <td>Keep format instructions; retry; consider OutputFixingParser</td>
            </tr>
            <tr>
              <td>
                <code>KeyError: &apos;fact_1&apos;</code>
              </td>
              <td>JsonOutputParser returned different keys</td>
              <td>Switch to StructuredOutputParser or PydanticOutputParser</td>
            </tr>
            <tr>
              <td>ImportError for StructuredOutputParser</td>
              <td>Imported from langchain_core</td>
              <td>
                <code>from langchain.output_parsers import StructuredOutputParser, ResponseSchema</code>
              </td>
            </tr>
            <tr>
              <td>Template complains about missing format_instructions</td>
              <td>Placeholder name does not match partial_variables</td>
              <td>Use the same spelling in both places</td>
            </tr>
            <tr>
              <td>
                Pydantic <code>ValidationError</code> on age
              </td>
              <td>Model returned age ≤ 18 or a non-integer</td>
              <td>Strengthen the prompt; retry; log the raw message content</td>
            </tr>
            <tr>
              <td>
                <code>chain.invoke({`{"topic": "..."}`})</code> asks for format_instruction
              </td>
              <td>partial_variables omitted</td>
              <td>Attach parser instructions when building the template</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Name every return type">
          For <code>template1 | model | parser | template2 | model | parser</code>, list the value
          that leaves each of the six stages when you invoke with a topic dict.
        </Callout>
        <p>
          <strong>Solution.</strong> prompt value → AIMessage → str → prompt value → AIMessage →
          str. The two parsers are the stages that turn messages into strings.
        </p>

        <Callout type="exercise" title="Exercise 2 — Why partial_variables?">
          A teammate puts <code>format_instructions</code> in <code>input_variables</code> and
          asks every caller to pass the instruction string. What goes wrong in a web API, and how
          do you fix the template?
        </Callout>
        <p>
          <strong>Solution.</strong> Callers would need to know parser internals. If they omit the
          field, invoke fails. If they pass a stale instruction, the parser and the prompt
          disagree. Put the instructions in <code>partial_variables</code> so invoke only needs{' '}
          <code>topic</code> or <code>place</code>.
        </p>

        <Callout type="exercise" title="Exercise 3 — Pick a parser">
          You use Gemma locally. You need <code>fact_1</code>, <code>fact_2</code>, and{' '}
          <code>fact_3</code> as strings. Types beyond &quot;these three keys exist&quot; do not
          matter. Which parser fits, and which import path?
        </Callout>
        <p>
          <strong>Solution.</strong> <code>StructuredOutputParser.from_response_schemas(...)</code>{' '}
          from <code>langchain.output_parsers</code>. JsonOutputParser may invent other keys.
          Pydantic would also work and is the better choice if you later add type checks.
        </p>

        <Callout type="exercise" title="Exercise 4 — Repair the Person chain">
          The model returns <code>{`{"name": "Nimal", "age": "17", "city": "Galle"}`}</code>. What
          happens with the playlist <code>Person</code> parser, and why?
        </Callout>
        <p>
          <strong>Solution.</strong> Pydantic may coerce <code>&quot;17&quot;</code> to{' '}
          <code>17</code>, then <code>gt=18</code> fails. You get a validation error. That is the
          parser doing its job: the record is the wrong shape for the rule you declared.
        </p>
      </Section>

      <DocPager path="/output-parsers" />
    </>
  )
}
