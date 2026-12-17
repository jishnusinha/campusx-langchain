import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'history', label: 'Why runnables?' },
  { id: 'interface', label: 'Four traits' },
  { id: 'categories', label: 'Two categories' },
  { id: 'sequence', label: 'RunnableSequence' },
  { id: 'parallel', label: 'RunnableParallel' },
  { id: 'passthrough', label: 'RunnablePassthrough' },
  { id: 'lambda', label: 'RunnableLambda' },
  { id: 'branch', label: 'RunnableBranch' },
  { id: 'lcel', label: 'LCEL shorthand' },
  { id: 'reference', label: 'Primitive table' },
]

export default function Runnables() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Videos 8–9 · Orchestration"
        title="Runnables (Deep Dive)"
        subtitle="Runnables are LangChain’s LEGO blocks: every component shares one interface, so prompts, models, parsers, and retrievers compose into pipelines—and those pipelines are themselves Runnables you can stack again."
        toc={toc}
      />

      <Section id="history" title="Why Runnables were invented">
        <p>
          After ChatGPT launched, LangChain evolved in stages. First it <strong>unified LLM APIs</strong>{' '}
          (OpenAI, Anthropic, Google) so swapping providers was a one-line change. Then it added{' '}
          <strong>modular helpers</strong> for real apps—document loaders, splitters, embeddings, vector
          stores, retrievers, memory, parsers.
        </p>
        <p>
          Stage three introduced <em>pre-built chains</em> like <code>LLMChain</code> and{' '}
          <code>RetrievalQA</code> because developers kept rewriting the same glue: format a prompt, call
          the model, parse output, or retrieve then answer. That helped—until LangChain maintained 50+
          specialized chain classes. The codebase grew heavy, and newcomers could not remember which chain
          fit which workflow.
        </p>
        <p>
          The root problem was <strong>non-standard method names</strong>. LLMs used <code>.predict()</code>
          , prompts used <code>.format()</code>, retrievers used{' '}
          <code>.get_relevant_documents()</code>, parsers used <code>.parse()</code>. Components could not
          chain like LEGO without a custom wrapper for every combination.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Many chain classes', tone: 'warm' },
            { label: 'One Runnable interface', tone: 'accent' },
            { label: 'LCEL pipes', tone: 'ink' },
          ]}
          caption="LangChain standardized components, then standardized composition"
        />
      </Section>

      <Section id="interface" title="Four characteristics of a Runnable">
        <FeatureGrid
          items={[
            {
              title: '1. Unit of work',
              body: 'Each Runnable does one job: format a template, call a model, parse a message, retrieve documents.',
            },
            {
              title: '2. Common interface',
              body: 'invoke (single input), batch (many inputs), stream (token/chunk streaming)—same names everywhere.',
            },
            {
              title: '3. Composable pipelines',
              body: 'Connect R₁ → R₂ → R₃ so output of one becomes input of the next without adapter code.',
            },
            {
              title: '4. Recursive composition',
              body: 'A composed chain is itself a Runnable, so you can pipe entire workflows into larger workflows.',
            },
          ]}
        />
        <Callout type="info" title="Under the hood (Video 8 demo)">
          The playlist rebuilds mini components (<code>NakliLLM</code>, <code>NakliPromptTemplate</code>)
          with an abstract <code>Runnable</code> base class, then a <code>RunnableConnector</code> that
          loops <code>invoke</code> calls—mirroring real LangChain. Production{' '}
          <code>ChatOpenAI</code> inherits through <code>BaseChatModel</code> →{' '}
          <code>RunnableSerializable</code> → <code>Runnable</code>.
        </Callout>
      </Section>

      <Section id="categories" title="Two categories of Runnables">
        <p>
          <strong>Task-specific Runnables</strong> are the components you already know—{' '}
          <code>ChatOpenAI</code>, <code>PromptTemplate</code>, <code>StrOutputParser</code>,{' '}
          <code>Retriever</code>—converted to the Runnable interface so they fit inside pipelines.
        </p>
        <p>
          <strong>Runnable primitives</strong> are the orchestration building blocks:{' '}
          <code>RunnableSequence</code>, <code>RunnableParallel</code>, <code>RunnablePassthrough</code>,{' '}
          <code>RunnableLambda</code>, and <code>RunnableBranch</code>. They control order, concurrency,
          identity, custom Python, and conditional routing.
        </p>
      </Section>

      <Section id="sequence" title="RunnableSequence">
        <p>
          Runs Runnables <strong>in order</strong>, passing each step&apos;s output as the next step&apos;s
          input. It is the explicit form of what LCEL writes as <code>a | b | c</code>.
        </p>
        <p>
          <strong>Demo:</strong> generate a joke about a topic, then explain that joke in a second LLM
          call.
        </p>
        <CodeBlock
          title="Explicit sequence"
          code={`from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

prompt1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"],
)
prompt2 = PromptTemplate(
    template="Explain the following joke - {text}",
    input_variables=["text"],
)
model = ChatOpenAI()
parser = StrOutputParser()

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
print(chain.invoke({"topic": "AI"}))`}
        />
      </Section>

      <Section id="parallel" title="RunnableParallel">
        <p>
          Executes multiple Runnables <strong>at the same time</strong> on the <em>same</em> input. The
          return value is a dict: branch name → branch output. Pairs naturally with a merge prompt that
          expects multiple variables.
        </p>
        <CodeBlock
          title="Tweet + LinkedIn from one topic"
          code={`from langchain_core.runnables import RunnableParallel, RunnableSequence

prompt1 = PromptTemplate(
    template="Generate a tweet about {topic}",
    input_variables=["topic"],
)
prompt2 = PromptTemplate(
    template="Generate a LinkedIn post about {topic}",
    input_variables=["topic"],
)

parallel_chain = RunnableParallel({
    "tweet": RunnableSequence(prompt1, model, parser),
    "linkedin": RunnableSequence(prompt2, model, parser),
})

result = parallel_chain.invoke({"topic": "AI"})
print(result["tweet"])
print(result["linkedin"])`}
        />
      </Section>

      <Section id="passthrough" title="RunnablePassthrough">
        <p>
          A no-op Runnable: <code>input → same input</code>. It shines when a later step would otherwise{' '}
          <em>replace</em> earlier context—for example, a joke-and-explanation chain that only returned
          the explanation and dropped the joke.
        </p>
        <CodeBlock
          title="Keep joke + explanation"
          code={`from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableSequence

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "explanation": RunnableSequence(prompt2, model, parser),
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
print(final_chain.invoke({"topic": "cricket"}))`}
        />
        <Callout type="tip">
          After the first sequence, the pipeline carries the joke string forward.{' '}
          <code>RunnablePassthrough</code> copies it into the <code>joke</code> key while the explanation
          branch runs on that same string.
        </Callout>
      </Section>

      <Section id="lambda" title="RunnableLambda">
        <p>
          Wraps any Python callable so it participates in LCEL—ideal for preprocessing, word counts, API
          calls, or filters. LLMs are unreliable at arithmetic; counting words in Python is exact.
        </p>
        <CodeBlock
          title="Joke + word count"
          code={`from langchain_core.runnables import RunnableLambda

def word_count(text: str) -> int:
    return len(text.split())

joke_gen_chain = prompt | model | parser

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_count),
})

final_chain = joke_gen_chain | parallel_chain
result = final_chain.invoke({"topic": "AI"})
print(f"{result['joke']}\\nword count - {result['word_count']}")`}
        />
      </Section>

      <Section id="branch" title="RunnableBranch">
        <p>
          Conditional execution: a list of <code>(predicate, runnable)</code> pairs, evaluated in order,
          plus a <strong>default</strong> runnable when no predicate matches—LangChain&apos;s{' '}
          <code>if / elif / else</code>.
        </p>
        <p>
          <strong>Demo:</strong> generate a long report; if it exceeds 300 words, summarize it; otherwise
          return it unchanged via <code>RunnablePassthrough()</code>.
        </p>
        <CodeBlock
          title="Length-based branch"
          code={`from langchain_core.runnables import RunnableBranch, RunnablePassthrough

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough(),
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)
print(final_chain.invoke({"topic": "Russia vs Ukraine"}))`}
        />
      </Section>

      <Section id="lcel" title="LCEL — the pipe shorthand">
        <p>
          Because <code>RunnableSequence</code> appears everywhere, LangChain promotes{' '}
          <strong>LangChain Expression Language</strong>: the same semantics, cleaner syntax.
        </p>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Explicit</th>
              <th>LCEL</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <code>RunnableSequence(prompt1, model, parser)</code>
              </td>
              <td>
                <code>prompt1 | model | parser</code>
              </td>
            </tr>
          </tbody>
        </table>
        <CodeBlock
          title="Branch example in LCEL"
          code={`report_gen_chain = prompt1 | model | parser

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, prompt2 | model | parser),
    RunnablePassthrough(),
)

final_chain = report_gen_chain | branch_chain`}
        />
      </Section>

      <Section id="reference" title="Primitive reference">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Primitive</th>
              <th>Role</th>
              <th>Input → output</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <code>RunnableSequence</code>
              </td>
              <td>Run steps in order (<code>|</code> in LCEL)</td>
              <td>Step n out → step n+1 in</td>
            </tr>
            <tr>
              <td>
                <code>RunnableParallel</code>
              </td>
              <td>Concurrent branches</td>
              <td>Same input → dict of outputs</td>
            </tr>
            <tr>
              <td>
                <code>RunnablePassthrough</code>
              </td>
              <td>Forward unchanged</td>
              <td>x → x</td>
            </tr>
            <tr>
              <td>
                <code>RunnableLambda</code>
              </td>
              <td>Custom Python</td>
              <td>x → func(x)</td>
            </tr>
            <tr>
              <td>
                <code>RunnableBranch</code>
              </td>
              <td>Conditional routing</td>
              <td>First matching branch (or default)</td>
            </tr>
          </tbody>
        </table>
        <Callout type="info">
          Code walkthrough:{' '}
          <a
            href="https://github.com/campusx-official/langchain-runnables"
            target="_blank"
            rel="noreferrer"
          >
            campusx-official/langchain-runnables
          </a>
        </Callout>
      </Section>

      <DocPager path="/runnables" />
    </article>
  )
}