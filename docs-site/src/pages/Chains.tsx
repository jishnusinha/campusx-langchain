import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'why-chains', label: 'Why chains?' },
  { id: 'lcel', label: 'LCEL & pipes' },
  { id: 'simple', label: 'Simple chain' },
  { id: 'sequential', label: 'Sequential' },
  { id: 'parallel', label: 'Parallel' },
  { id: 'conditional', label: 'Conditional' },
  { id: 'summary', label: 'Quick reference' },
]

export default function Chains() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Video 7 · Orchestration"
        title="Chains"
        subtitle="Every real LLM app is a sequence of small steps—prompt formatting, model calls, parsing, routing. Chains turn that glue code into declarative pipelines you invoke once, built with LangChain Expression Language (LCEL) and the pipe operator."
        toc={toc}
      />

      <Section id="why-chains" title="Why chains exist">
        <p>
          Before chains, you manually wired each step: call <code>prompt.invoke()</code>, pass the
          result into <code>llm.invoke()</code>, then dig out <code>result.content</code> and parse it.
          That works for a demo, but complex apps (report → summary → email, or retrieval → answer)
          become fragile and hard to read.
        </p>
        <p>
          A <strong>chain</strong> connects every step so the output of one stage automatically
          becomes the input of the next. You supply data only to the <em>first</em> step and call{' '}
          <code>chain.invoke(...)</code> once. LangChain handles the plumbing.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Your input', tone: 'ink' },
            { label: 'Step 1', tone: 'default' },
            { label: 'Step 2', tone: 'accent' },
            { label: 'Final output', tone: 'warm' },
          ]}
          caption="One invoke at the front; outputs flow forward through the pipeline"
        />
        <Callout type="info" title="What you already know">
          This video builds on Models, Prompts, Structured Output, and Output Parsers. Video 8 goes
          deeper under the hood with <strong>Runnables</strong>—the interface that makes LCEL work.
        </Callout>
      </Section>

      <Section id="lcel" title="LangChain Expression Language (LCEL)">
        <p>
          LCEL is LangChain&apos;s declarative syntax for chains. You compose Runnables with the pipe
          operator <code>|</code>, read left to right like a Unix pipeline:
        </p>
        <CodeBlock
          title="The canonical three-step chain"
          code={`chain = prompt | model | parser`}
        />
        <p>
          Each piece (prompt template, chat model, output parser) is a <strong>Runnable</strong> with
          the same methods—<code>invoke</code>, <code>batch</code>, <code>stream</code>—so they snap
          together without custom wrapper classes.
        </p>
        <p>
          To visualize any chain, LangChain can print an ASCII graph of the pipeline—handy when
          debugging parallel branches or conditional routes:
        </p>
        <CodeBlock code={`chain.get_graph().print_ascii()`} />
      </Section>

      <Section id="simple" title="Simple chain">
        <p>
          <strong>Goal:</strong> take a topic from the user (e.g. &quot;cricket&quot;) and return five
          interesting facts as a plain string.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'PromptTemplate', tone: 'default' },
            { label: 'ChatOpenAI', tone: 'accent' },
            { label: 'StrOutputParser', tone: 'warm' },
          ]}
          caption="prompt | model | parser"
        />
        <CodeBlock
          title="simple_chain.py"
          code={`from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"],
)
model = ChatOpenAI()
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"topic": "cricket"})
print(result)`}
        />
      </Section>

      <Section id="sequential" title="Sequential chain">
        <p>
          When you need <em>multiple</em> LLM calls in a fixed order, extend the pipe: the string
          output of the first pass becomes the <code>text</code> variable for the second prompt.
        </p>
        <p>
          <strong>Goal:</strong> generate a detailed report on a topic, then compress it into a
          five-bullet summary.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'prompt₁ → model → parser', tone: 'default' },
            { label: 'prompt₂ → model → parser', tone: 'accent' },
          ]}
          caption="Linear multi-LLM pipeline—no branching"
        />
        <CodeBlock
          title="sequential_chain.py"
          code={`from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"],
)
prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text:\\n{text}",
    input_variables=["text"],
)

model = ChatOpenAI()
parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"topic": "Unemployment in India"})
print(result)`}
        />
        <Callout type="tip">
          The middle <code>parser</code> turns the AIMessage into a string so <code>prompt2</code> can
          inject it as <code>{'{text}'}</code>. Without a parser, the next prompt would receive a
          message object, not readable prose.
        </Callout>
      </Section>

      <Section id="parallel" title="Parallel chain">
        <p>
          Sometimes two tasks should run on the <em>same</em> input at once—notes and a quiz from one
          long document, or a tweet and a LinkedIn post from one topic.{' '}
          <code>RunnableParallel</code> runs branches concurrently and returns a <strong>dictionary</strong>{' '}
          keyed by branch name.
        </p>
        <p>
          <strong>Goal:</strong> from a technical article (e.g. scikit-learn SVM docs), generate
          simple study notes with OpenAI, a five-question quiz with Anthropic, then merge both into one
          document with a third prompt.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Long text', tone: 'ink' },
            { label: 'notes branch', tone: 'default' },
            { label: 'quiz branch', tone: 'accent' },
            { label: 'merge prompt', tone: 'warm' },
          ]}
          caption="Parallel branches share input; merge step consumes the dict"
        />
        <CodeBlock
          title="parallel_chain.py (core structure)"
          code={`from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

model1 = ChatOpenAI()
model2 = ChatAnthropic(model="claude-3-5-sonnet-20241022")
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Write short, simple notes from this text:\\n{text}",
    input_variables=["text"],
)
prompt2 = PromptTemplate(
    template="Create 5 short Q&A quiz items from this text:\\n{text}",
    input_variables=["text"],
)
prompt3 = PromptTemplate(
    template="Merge notes and quiz into one study sheet.\\nNotes: {notes}\\nQuiz: {quiz}",
    input_variables=["notes", "quiz"],
)

parallel_chain = RunnableParallel({
    "notes": prompt1 | model1 | parser,
    "quiz": prompt2 | model2 | parser,
})

chain = parallel_chain | prompt3 | model1 | parser

result = chain.invoke({"text": svm_page_text})
print(result)`}
        />
        <Callout type="warn" title="Model name matters">
          In the playlist demo, an outdated Anthropic model id returned a 404. Pin a current model
          string from the provider&apos;s docs when you run parallel chains in production.
        </Callout>
      </Section>

      <Section id="conditional" title="Conditional chain">
        <p>
          Not every user input should follow the same path. Product feedback might need a thank-you
          reply when sentiment is positive and an escalation template when it is negative.{' '}
          <code>RunnableBranch</code> is LangChain&apos;s <code>if / elif / else</code>.
        </p>
        <p>
          <strong>Step 1 — reliable classification.</strong> A plain string parser is risky: the model
          might return &quot;The sentiment is negative&quot; instead of exactly <code>negative</code>,
          breaking your lambdas. Use <code>PydanticOutputParser</code> with{' '}
          <code>Literal[&quot;positive&quot;, &quot;negative&quot;]</code> for a typed, parseable label.
        </p>
        <CodeBlock
          title="Structured sentiment"
          code={`from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the customer feedback"
    )

parser2 = PydanticOutputParser(pydantic_object=Feedback)
classifier_chain = prompt1 | model | parser2`}
        />
        <p>
          <strong>Step 2 — branch on the parsed object.</strong> Each tuple is{' '}
          <code>(condition, runnable)</code>. The last argument is the default branch, often wrapped in{' '}
          <code>RunnableLambda</code> for a fallback message.
        </p>
        <CodeBlock
          title="conditional_chain.py"
          code={`from langchain_core.runnables import RunnableBranch, RunnableLambda

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt2 | model | parser),
    (lambda x: x.sentiment == "negative", prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment"),
)

chain = classifier_chain | branch_chain
print(chain.invoke({"feedback": "This is a beautiful phone"}))`}
        />
        <FlowDiagram
          nodes={[
            { label: 'Feedback', tone: 'ink' },
            { label: 'Classifier', tone: 'default' },
            { label: 'Branch', tone: 'accent' },
            { label: 'One response path', tone: 'warm' },
          ]}
          caption="Only one downstream chain runs per invocation"
        />
      </Section>

      <Section id="summary" title="Quick reference">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Chain type</th>
              <th>Shape</th>
              <th>Key tool</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Simple</td>
              <td>
                <code>prompt | model | parser</code>
              </td>
              <td>Pipe operator (LCEL)</td>
            </tr>
            <tr>
              <td>Sequential</td>
              <td>Linear multi-LLM pipeline</td>
              <td>Extended <code>|</code> chain</td>
            </tr>
            <tr>
              <td>Parallel</td>
              <td>Concurrent branches → merge</td>
              <td>
                <code>RunnableParallel</code>
              </td>
            </tr>
            <tr>
              <td>Conditional</td>
              <td>Classify → route</td>
              <td>
                <code>RunnableBranch</code> + <code>RunnableLambda</code>
              </td>
            </tr>
          </tbody>
        </table>

        <FeatureGrid
          items={[
            {
              title: 'Declare, don’t glue',
              body: 'LCEL keeps orchestration visible in one expression. Refactors are diffs on pipes, not rewired invoke calls scattered across files.',
            },
            {
              title: 'Parse before you branch',
              body: 'Conditional chains need predictable types. Pydantic (or native structured output) beats hoping the model returns an exact keyword.',
            },
            {
              title: 'Graph your chain',
              body: 'get_graph().print_ascii() surfaces hidden parallel or branch nodes—especially after you merge RunnableParallel with a merge prompt.',
            },
          ]}
        />
        <Callout type="info">
          Reference repos from the playlist:{' '}
          <a href="https://github.com/campusx-official/langchain-chains" target="_blank" rel="noreferrer">
            campusx-official/langchain-chains
          </a>
        </Callout>
      </Section>

      <DocPager path="/chains" />
    </article>
  )
}