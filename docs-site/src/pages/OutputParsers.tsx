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
        subtitle="When native structured output is unavailable—or you want one parsing layer for every provider—output parsers turn raw model text into strings, JSON, field-scoped dicts, or validated Pydantic objects inside LCEL chains."
        toc={[
          { id: 'recap', label: 'Why parsers?' },
          { id: 'what-are', label: 'What are output parsers?' },
          { id: 'str', label: 'StrOutputParser' },
          { id: 'json', label: 'JsonOutputParser' },
          { id: 'structured', label: 'StructuredOutputParser' },
          { id: 'pydantic', label: 'PydanticOutputParser' },
          { id: 'comparison', label: 'Comparison table' },
          { id: 'more', label: 'Other parsers' },
        ]}
      />

      <Section id="recap" title="Recap: why output parsers?">
        <p>
          LLMs return unstructured text by default. That text cannot flow directly into databases or
          strictly typed APIs without a parsing step.
        </p>
        <p>From the structured-output video, models fall into two buckets:</p>
        <ul>
          <li>
            <strong>Native structured output</strong> — GPT, Claude, Gemini → prefer{' '}
            <code>with_structured_output()</code> when it fits.
          </li>
          <li>
            <strong>No native support</strong> — Many smaller open-source models → output parsers (or
            prompt + parser combos).
          </li>
        </ul>
        <Callout type="info" title="Works everywhere">
          Output parsers integrate with <em>both</em> model types. Even with GPT you may still pipe{' '}
          <code>StrOutputParser</code> in multi-step chains for clean string handoff between stages.
        </Callout>
      </Section>

      <Section id="what-are" title="What are output parsers?">
        <p>
          Output parsers are LangChain classes that convert model responses into predictable Python
          types—improving consistency, validation, and chain composition.
        </p>
        <p>This page focuses on the four parsers covered in depth in the playlist:</p>
        <ol>
          <li><code>StrOutputParser</code></li>
          <li><code>JsonOutputParser</code></li>
          <li><code>StructuredOutputParser</code></li>
          <li><code>PydanticOutputParser</code></li>
        </ol>
      </Section>

      <Section id="str" title="StrOutputParser">
        <p>
          The simplest parser: given a message object (content plus metadata like token usage), return{' '}
          <strong>only the string content</strong>. You could write <code>result.content</code> yourself;
          the parser shines inside pipelines.
        </p>
        <p>
          Demo scenario: generate a long report on &quot;black hole,&quot; then summarize that report in
          five lines—two LLM calls chained without manual extraction between steps.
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
          caption="StrOutputParser passes plain text between chain stages"
        />

        <CodeBlock
          title="Multi-step chain with StrOutputParser"
          code={`from langchain_core.prompts import PromptTemplate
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
        />
      </Section>

      <Section id="json" title="JsonOutputParser">
        <p>
          Forces the model to answer as a JSON object; the parser returns a Python <code>dict</code>.
          The usual pattern injects format instructions via <code>partial_variables</code> because they
          are known at build time—not supplied by the user at invoke time.
        </p>

        <CodeBlock
          title="JsonOutputParser + get_format_instructions()"
          code={`from langchain_core.output_parsers import JsonOutputParser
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
        />

        <Callout type="warn" title="No schema enforcement">
          <code>JsonOutputParser</code> asks for JSON but cannot guarantee key names. You might request
          five facts and get a nested <code>facts_about_black_holes</code> list instead of{' '}
          <code>fact_1</code>, <code>fact_2</code>, …—use{' '}
          <code>StructuredOutputParser</code> or <code>PydanticOutputParser</code> when keys matter.
        </Callout>
      </Section>

      <Section id="structured" title="StructuredOutputParser">
        <p>
          Builds instructions from a list of <code>ResponseSchema</code> objects (name + description)
          so the model knows which keys to populate—fixing <code>JsonOutputParser</code>&apos;s shape
          problem.
        </p>
        <p>
          <strong>Import note:</strong> lives in <code>langchain.output_parsers</code> (umbrella package),
          not <code>langchain_core.output_parsers</code>.
        </p>

        <CodeBlock
          title="Three named facts about a topic"
          code={`from langchain.output_parsers import StructuredOutputParser, ResponseSchema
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
        />

        <p>
          Limitation: still <strong>no strict validation</strong>. If you expect <code>age: int</code> and
          the model returns <code>&quot;35 years&quot;</code>, the parser accepts the string.
        </p>
      </Section>

      <Section id="pydantic" title="PydanticOutputParser">
        <p>
          Combines schema instructions with Pydantic <code>BaseModel</code> validation—type safety,
          constraints like <code>gt=18</code>, and clean chain integration via{' '}
          <code>langchain_core.output_parsers</code>.
        </p>

        <CodeBlock
          title="Person model with age constraint"
          code={`from langchain_core.output_parsers import PydanticOutputParser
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
        />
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
      </Section>

      <Section id="more" title="Other built-in parsers">
        <p>
          LangChain also ships parsers for CSV, lists, Markdown, XML, enums, datetimes, and{' '}
          <code>OutputFixingParser</code> (retry when parsing fails). Reach for them when your downstream
          system expects a specific serialization—not plain JSON dicts.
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
          The <strong>Chains</strong> page extends these pipes into sequential, parallel, and conditional
          workflows—the orchestration layer that ties Models, Prompts, and parsers together.
        </Callout>
      </Section>

      <DocPager path="/output-parsers" />
    </>
  )
}