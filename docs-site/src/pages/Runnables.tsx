import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'
import { UnderstandPython } from '../dsa-with-python/components'

const toc = [
  { id: 'history', label: 'Why runnables?' },
  { id: 'story', label: 'LEGO-block story' },
  { id: 'naive', label: 'Mismatched methods' },
  { id: 'interface', label: 'Four traits' },
  { id: 'nakli', label: 'Nakli rebuild' },
  { id: 'categories', label: 'Two categories' },
  { id: 'sequence', label: 'RunnableSequence' },
  { id: 'parallel', label: 'RunnableParallel' },
  { id: 'passthrough', label: 'RunnablePassthrough' },
  { id: 'lambda', label: 'RunnableLambda' },
  { id: 'branch', label: 'RunnableBranch' },
  { id: 'dry-run', label: 'Dry runs' },
  { id: 'lcel', label: 'LCEL shorthand' },
  { id: 'reference', label: 'Primitive table' },
  { id: 'mistakes', label: 'Misconceptions' },
  { id: 'troubleshoot', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function Runnables() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Videos 8–9 · Orchestration"
        title="Runnables (Deep Dive)"
        subtitle="Runnables are LangChain’s LEGO blocks: every component shares one interface, so prompts, models, parsers, and retrievers compose into pipelines, and those pipelines are themselves Runnables you can stack again."
        toc={toc}
      />

      <Section id="history" title="Why Runnables were invented">
        <p>
          After ChatGPT launched, LangChain evolved in stages. First it <strong>unified LLM APIs</strong>{' '}
          (OpenAI, Anthropic, Google) so swapping providers was a one-line change. Then it added{' '}
          <strong>modular helpers</strong> for real apps: document loaders, splitters, embeddings,
          vector stores, retrievers, memory, parsers.
        </p>
        <p>
          Stage three introduced <em>pre-built chains</em> like <code>LLMChain</code> and{' '}
          <code>RetrievalQA</code> because developers kept rewriting the same glue: format a prompt,
          call the model, parse output, or retrieve then answer. That helped, until LangChain
          maintained 50+ specialized chain classes. The codebase grew heavy, and newcomers could not
          remember which chain fit which workflow.
        </p>
        <p>
          The root problem was <strong>non-standard method names</strong>. LLMs used{' '}
          <code>.predict()</code>, prompts used <code>.format()</code>, retrievers used{' '}
          <code>.get_relevant_documents()</code>, parsers used <code>.parse()</code>. Components
          could not chain like LEGO without a custom wrapper for every combination.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Many chain classes', tone: 'warm' },
            { label: 'One Runnable interface', tone: 'accent' },
            { label: 'LCEL pipes', tone: 'ink' },
          ]}
          caption="Arrow 1: specialized chains multiplied. Arrow 2: every component gained invoke/batch/stream. Arrow 3: pipes became the composition language."
        />
        <p>
          Videos 8 and 9 are the payoff of the Chains lesson. Chains showed the shapes. Runnables
          explain the shared socket that makes those shapes possible.
        </p>
      </Section>

      <Section id="story" title="Story: five toys, five different plugs">
        <p>
          Imagine a desk with a prompt toy, a model toy, a parser toy, and a retriever toy. Each
          toy does useful work. Each toy also has a unique plug: twist, push, slide, magnet. To
          connect prompt → model you build a custom adapter. To connect model → parser you build
          another. To insert a retriever in front, you start over.
        </p>
        <p>
          A Runnable is a shared plug. Every toy still does its own job. Every toy now accepts{' '}
          <code>invoke</code>. Once the plugs match, a connector can loop through a list of toys,
          and a pipe can spell that list as <code>prompt | model | parser</code>.
        </p>
      </Section>

      <Section id="naive" title="Naive failure: adapters for every pair">
        <p>
          Before a shared interface, a two-step app looks like this:
        </p>
        <CodeBlock
          title="Old method names, manual adapters"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

filled = prompt.format(topic="AI")          # PromptTemplate API
raw = llm.predict(filled)                    # legacy LLM API
text = parser.parse(raw)                     # parser API

docs = retriever.get_relevant_documents(query)  # yet another verb`}
          classification="Continuation"
        />
        <p>
          Each line is clear in isolation. Composition is the tax. A helper that wants &quot;run
          this component on one input&quot; cannot call a single method. Batching and streaming
          each need their own adapters. Pre-built chain classes papered over popular combinations
          and left every new combination as homework.
        </p>
        <p>
          The Runnable move is small and strict: pick one verb for &quot;run once,&quot; one for
          &quot;run many,&quot; and one for &quot;run with partial outputs,&quot; then teach every
          component those verbs.
        </p>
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
              body: 'invoke (single input), batch (many inputs), stream (token/chunk streaming): same names everywhere.',
            },
            {
              title: '3. Composable pipelines',
              body: 'Connect R1 → R2 → R3 so output of one becomes input of the next without adapter code.',
            },
            {
              title: '4. Recursive composition',
              body: 'A composed chain is itself a Runnable, so you can pipe entire workflows into larger workflows.',
            },
          ]}
        />
        <p>
          Trait 2 is the one you feel in code. After you learn <code>invoke</code> on a prompt, you
          already know how to run a model, a parser, a retriever, and a whole chain. Trait 4 is
          why <code>joke_gen_chain | parallel_chain</code> is legal: the left side is a sequence,
          and a sequence is still a Runnable.
        </p>
        <Callout type="info" title="Under the hood (Video 8 demo)">
          The playlist rebuilds mini components (<code>NakliLLM</code>, <code>NakliPromptTemplate</code>)
          with an abstract <code>Runnable</code> base class, then a <code>RunnableConnector</code> that
          loops <code>invoke</code> calls, mirroring real LangChain. Production{' '}
          <code>ChatOpenAI</code> inherits through <code>BaseChatModel</code> →{' '}
          <code>RunnableSerializable</code> → <code>Runnable</code>.
        </Callout>
      </Section>

      <Section id="nakli" title="Rebuild the idea: Nakli runnables">
        <p>
          The video writes toy classes so the interface is visible. Read this as a teaching model.
          Production LangChain is larger, and the contract is the same: implement{' '}
          <code>invoke</code>, then a connector can chain you.
        </p>
        <CodeBlock
          title="A tiny Runnable world"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install abc random

from abc import ABC, abstractmethod
import random

class Runnable(ABC):
    @abstractmethod
    def invoke(self, input_data):
        pass

class NakliLLM(Runnable):
    def invoke(self, prompt):
        responses = [
            "Delhi is the capital of India",
            "IPL is a cricket league",
            "AI will change software",
        ]
        return {"response": random.choice(responses)}

class NakliPromptTemplate(Runnable):
    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables

    def invoke(self, input_dict):
        return self.template.format(**input_dict)

class NakliStrParser(Runnable):
    def invoke(self, llm_output):
        return llm_output["response"]

class RunnableConnector(Runnable):
    def __init__(self, runnable_list):
        self.runnable_list = runnable_list

    def invoke(self, input_data):
        for runnable in self.runnable_list:
            input_data = runnable.invoke(input_data)
        return input_data

template = NakliPromptTemplate("Write a poem about {topic}", ["topic"])
llm = NakliLLM()
parser = NakliStrParser()

chain = RunnableConnector([template, llm, parser])
print(chain.invoke({"topic": "India"}))`}
          classification="Standalone — Offline"
        />
        <h3>Dry run of the Nakli chain</h3>
        <ol>
          <li>
            <code>chain.invoke({`{"topic": "India"}`})</code> starts the connector loop with that
            dict.
          </li>
          <li>
            <code>NakliPromptTemplate.invoke</code> returns the string{' '}
            <code>&quot;Write a poem about India&quot;</code>.
          </li>
          <li>
            <code>NakliLLM.invoke</code> ignores the poetic request (it is a toy) and returns{' '}
            <code>{`{"response": "..."}`}</code>.
          </li>
          <li>
            <code>NakliStrParser.invoke</code> returns the string inside <code>response</code>.
          </li>
          <li>
            The connector returns that string. Notice the loop: each output becomes the next
            input. That loop is the ancestor of <code>RunnableSequence</code>.
          </li>
        </ol>
        <p>
          Parameter rationale: <code>RunnableConnector</code> stores a list because order matters.
          The abstract <code>invoke</code> forces every toy to accept one argument and return one
          value. Without that rule, the loop could not be written once.
        </p>
      </Section>

      <Section id="categories" title="Two categories of Runnables">
        <p>
          <strong>Task-specific Runnables</strong> are the components you already know:{' '}
          <code>ChatOpenAI</code>, <code>PromptTemplate</code>, <code>StrOutputParser</code>,{' '}
          <code>Retriever</code>. They were converted to the Runnable interface so they fit inside
          pipelines.
        </p>
        <p>
          <strong>Runnable primitives</strong> are the orchestration building blocks:{' '}
          <code>RunnableSequence</code>, <code>RunnableParallel</code>, <code>RunnablePassthrough</code>,{' '}
          <code>RunnableLambda</code>, and <code>RunnableBranch</code>. They control order,
          concurrency, identity, custom Python, and conditional routing.
        </p>
        <p>
          Intuition: task-specific runnables are the appliances. Primitives are the wiring:
          series, parallel, a straight cable, a custom adapter, a switch.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Task runnables', tone: 'default' },
            { label: 'Primitives', tone: 'accent' },
            { label: 'Larger runnable', tone: 'warm' },
          ]}
          caption="Arrow 1: prompts, models, and parsers plug into primitives. Arrow 2: the wired graph is itself a runnable you can invoke or nest."
        />
      </Section>

      <Section id="sequence" title="RunnableSequence">
        <p>
          Runs Runnables <strong>in order</strong>, passing each step&apos;s output as the next
          step&apos;s input. It is the explicit form of what LCEL writes as <code>a | b | c</code>.
        </p>
        <p>
          <strong>Demo:</strong> generate a joke about a topic, then explain that joke in a second
          LLM call.
        </p>
        <CodeBlock
          title="Explicit sequence"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-core
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import ChatOpenAI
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
          classification="Standalone — API Required"
        />

        <h3>Why six arguments, in that order</h3>
        <ol>
          <li>
            <code>prompt1</code> needs <code>{'{topic}'}</code>, so the sequence starts with the
            user dict.
          </li>
          <li>
            <code>model</code> turns the filled joke prompt into an <code>AIMessage</code>.
          </li>
          <li>
            <code>parser</code> turns that message into a joke string. <code>prompt2</code> needs
            a string (or a dict with <code>text</code>).
          </li>
          <li>
            <code>prompt2</code> wraps the joke in an explanation instruction.
          </li>
          <li>
            The second <code>model</code> writes the explanation.
          </li>
          <li>
            The second <code>parser</code> returns the explanation string. The joke itself is gone
            from the return value. Passthrough, later on this page, is how you keep it.
          </li>
        </ol>

        <h3>Intermediate values for topic = AI</h3>
        <ol>
          <li>Input dict <code>{`{"topic": "AI"}`}</code></li>
          <li>prompt1 → &quot;Write a joke about AI&quot;</li>
          <li>model → AIMessage with a joke</li>
          <li>parser → joke string, for example &quot;Why did the neural net break up? It had too many layers.&quot;</li>
          <li>prompt2 → &quot;Explain the following joke - Why did the neural net...&quot;</li>
          <li>model → AIMessage with an explanation</li>
          <li>parser → explanation string, which is what <code>print</code> shows</li>
        </ol>
        <Callout type="info" title="Playlist import">
          The official script imports <code>RunnableSequence</code> from{' '}
          <code>langchain.schema.runnable</code>. Prefer <code>langchain_core.runnables</code> in
          new code. The constructor arguments stay the same.
        </Callout>
      </Section>

      <Section id="parallel" title="RunnableParallel">
        <p>
          Executes multiple Runnables <strong>at the same time</strong> on the <em>same</em> input.
          The return value is a dict: branch name → branch output. Pairs naturally with a merge
          prompt that expects multiple variables.
        </p>
        <p>
          Design rationale: social posts from one topic should not wait on each other. A tweet
          chain and a LinkedIn chain both need <code>{'{topic}'}</code>. Parallel runs them
          together and labels the results so later code can pick <code>result[&quot;tweet&quot;]</code>.
        </p>
        <CodeBlock
          title="Tweet + LinkedIn from one topic"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import RunnableParallel, RunnableSequence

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
          classification="Continuation"
        />

        <h3>What each branch returns</h3>
        <p>
          Both branches receive the same invoke dict. The tweet branch runs prompt1 → model →
          parser and yields a short string. The LinkedIn branch yields a longer string. The
          parallel runnable then returns:
        </p>
        <CodeBlock
          title="Example parallel output"
          language="json"
          code={`{
  "tweet": "AI is changing how we write software. #AI",
  "linkedin": "Teams are adopting AI assistants to draft, review, and ship faster..."
}`}
        />
        <p>
          The keys <code>tweet</code> and <code>linkedin</code> are names you chose. They become
          the API of this stage. Downstream code should treat those names as a contract.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'topic dict', tone: 'ink' },
            { label: 'tweet sequence', tone: 'default' },
            { label: 'linkedin sequence', tone: 'accent' },
            { label: 'dict of posts', tone: 'warm' },
          ]}
          caption="The first arrow copies the same input into both sequences. Each sequence returns a string. The last arrow packs those strings under the branch names."
        />
      </Section>

      <Section id="passthrough" title="RunnablePassthrough">
        <p>
          A no-op Runnable: <code>input → same input</code>. It shines when a later step would
          otherwise <em>replace</em> earlier context. The joke-and-explanation sequence only
          returned the explanation and dropped the joke. Passthrough copies the joke into the
          output dict while the explanation branch still runs.
        </p>
        <CodeBlock
          title="Keep joke + explanation"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableSequence

joke_gen_chain = RunnableSequence(prompt1, model, parser)

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "explanation": RunnableSequence(prompt2, model, parser),
})

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
print(final_chain.invoke({"topic": "cricket"}))`}
          classification="Continuation"
        />
        <UnderstandPython decoderId="pipe" repoId="document-formatting">
          RunnableParallel sends the same input down each named branch. RunnablePassthrough copies
          that input into the joke key. The pipe then feeds the parallel dict into the next stage.
        </UnderstandPython>
        <Callout type="tip">
          After the first sequence, the pipeline carries the joke string forward.{' '}
          <code>RunnablePassthrough</code> copies it into the <code>joke</code> key while the
          explanation branch runs on that same string.
        </Callout>

        <h3>Dry run for topic = cricket</h3>
        <ol>
          <li>
            <code>joke_gen_chain</code> returns a joke string, for example &quot;Why did the
            batsman bring a ladder? He heard the bowler was a Yorker specialist... wait.&quot;
          </li>
          <li>
            That string becomes the input of <code>parallel_chain</code>.
          </li>
          <li>
            The <code>joke</code> branch is passthrough, so it returns the same string unchanged.
          </li>
          <li>
            The <code>explanation</code> branch feeds the string into <code>prompt2</code>, which
            maps a bare string onto <code>{'{text}'}</code>, then the model explains the joke.
          </li>
          <li>
            The parallel stage returns{' '}
            <code>{`{"joke": "...", "explanation": "..."}`}</code>.
          </li>
        </ol>
        <p>
          Without passthrough, a sequence of joke generation followed by explanation would print
          only the explanation. The user asked for both. Passthrough is the identity function,
          placed where you need to keep a value alive.
        </p>
      </Section>

      <Section id="lambda" title="RunnableLambda">
        <p>
          Wraps any Python callable so it participates in LCEL. Use it for preprocessing, word
          counts, API calls, or filters. LLMs are unreliable at arithmetic. Counting words in
          Python is exact.
        </p>
        <CodeBlock
          title="Joke + word count"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableParallel

from langchain_core.runnables import RunnableLambda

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
          classification="Continuation"
        />

        <h3>Line-by-line</h3>
        <ol>
          <li>
            <code>word_count</code> is an ordinary function: string in, integer out.{' '}
            <code>text.split()</code> splits on whitespace; <code>len</code> counts the pieces.
          </li>
          <li>
            <code>RunnableLambda(word_count)</code> gives that function <code>invoke</code>, so it
            can sit in a parallel branch.
          </li>
          <li>
            After the joke chain, both branches receive the joke string. Passthrough returns the
            joke. The lambda returns an integer such as <code>18</code>.
          </li>
          <li>
            <code>result</code> is <code>{`{"joke": "...", "word_count": 18}`}</code>. The f-string
            prints both fields.
          </li>
        </ol>
        <p>
          The playlist formats the same output with{' '}
          <code>{'"{} \\n word count - {}".format(result[\'joke\'], result[\'word_count\'])'}</code>.
          Either print style is fine. The chain design is the lesson: keep the joke, compute a
          deterministic side value in Python, return both.
        </p>
        <Callout type="practice" title="Industry practice">
          Put exact work in <code>RunnableLambda</code>: parsing dates, clamping scores, counting
          tokens with a real tokenizer. Ask the model for language, then check the language with
          code.
        </Callout>
      </Section>

      <Section id="branch" title="RunnableBranch">
        <p>
          Conditional execution: a list of <code>(predicate, runnable)</code> pairs, evaluated in
          order, plus a <strong>default</strong> runnable when no predicate matches. This is
          LangChain&apos;s <code>if / elif / else</code>.
        </p>
        <p>
          <strong>Demo:</strong> generate a long report; if it exceeds 300 words, summarize it;
          otherwise return it unchanged via <code>RunnablePassthrough()</code>.
        </p>
        <CodeBlock
          title="Length-based branch"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableSequence

from langchain_core.runnables import RunnableBranch, RunnablePassthrough

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough(),
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)
print(final_chain.invoke({"topic": "Russia vs Ukraine"}))`}
          classification="Continuation"
        />

        <h3>How the predicate sees its input</h3>
        <p>
          After <code>report_gen_chain</code>, the branch receives a report string.{' '}
          <code>x.split()</code> is valid because <code>x</code> is that string.{' '}
          <code>len(...) &gt; 300</code> is a cheap Python check. If it is true, the summarize
          sequence runs and <code>prompt2</code> fills <code>{'{text}'}</code> with the report. If
          it is false, passthrough returns the original report.
        </p>
        <p>
          Parameter rationale for 300: it is a demo threshold, chosen so a &quot;detailed
          report&quot; often trips the summarizer while a short answer would pass through. In a
          product you would pick the threshold from UI limits or token budgets, and you might
          count tokens with a lambda for more accuracy than <code>split()</code>.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'topic dict', tone: 'ink' },
            { label: 'report string', tone: 'default' },
            { label: 'len > 300 ?', tone: 'accent' },
            { label: 'summary or original', tone: 'warm' },
          ]}
          caption="Arrow 1: generate the report. Arrow 2: measure length in Python. Arrow 3: one path runs. Arrow 4: the caller always receives a string."
        />
        <p>
          Only one arm runs. A 120-word report never pays for the summary model call. That is the
          operational reason to branch instead of always summarizing.
        </p>
      </Section>

      <Section id="dry-run" title="Dry runs for each primitive">
        <h3>Sequence</h3>
        <p>
          <code>{`{"topic": "AI"}`}</code> → joke prompt → joke message → joke string → explain
          prompt → explanation message → explanation string.
        </p>
        <h3>Parallel</h3>
        <p>
          <code>{`{"topic": "AI"}`}</code> enters both sequences. Output is a dict with{' '}
          <code>tweet</code> and <code>linkedin</code> strings.
        </p>
        <h3>Passthrough</h3>
        <p>
          Joke string enters the parallel pair. Output keeps <code>joke</code> and adds{' '}
          <code>explanation</code>.
        </p>
        <h3>Lambda</h3>
        <p>
          Joke string enters passthrough and <code>word_count</code>. Output is joke plus integer.
        </p>
        <h3>Branch</h3>
        <p>
          A 450-word report matches the first predicate and becomes a summary string. A 180-word
          report misses the predicate and returns unchanged through passthrough.
        </p>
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
        <p>
          The pipe builds a sequence. Parallel, passthrough, lambda, and branch stay explicit
          constructors, and their branch bodies can still use pipes. That mix is the everyday
          style: pipes for linear runs, named primitives for fan-out and routing.
        </p>
        <CodeBlock
          title="Branch example in LCEL"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

report_gen_chain = prompt1 | model | parser

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, prompt2 | model | parser),
    RunnablePassthrough(),
)

final_chain = report_gen_chain | branch_chain`}
          classification="Continuation"
        />
        <p>
          Compare this with the explicit branch demo. <code>prompt2 | model | parser</code> is
          the LCEL spelling of <code>RunnableSequence(prompt2, model, parser)</code>.{' '}
          <code>report_gen_chain | branch_chain</code> is the LCEL spelling of{' '}
          <code>RunnableSequence(report_gen_chain, branch_chain)</code>. Invoke behavior is the
          same.
        </p>
        <p>
          You can mix styles while learning. When you read someone else&apos;s code, translate
          every <code>|</code> back into a sequence in your head until the types feel obvious.
        </p>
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
        <p>
          Memorize the output column. Most chain bugs are type bugs: a prompt received a message,
          a merge step received a string, a predicate expected a dict and got a Pydantic object.
          If you can say what each primitive returns, you can debug the pipe.
        </p>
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

      <Section id="mistakes" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;Runnable is a model wrapper only.&quot;</strong> Prompts, parsers,
            retrievers, lambdas, and whole chains are runnables too.
          </li>
          <li>
            <strong>&quot;Passthrough does nothing, so it is useless.&quot;</strong> Identity is
            how you keep a value while a sibling branch transforms a copy.
          </li>
          <li>
            <strong>&quot;Parallel returns a tuple in branch order.&quot;</strong> It returns a
            dict. Names matter more than order.
          </li>
          <li>
            <strong>&quot;Branch runs every matching predicate.&quot;</strong> It runs the first
            match, then stops. Order your conditions from specific to general.
          </li>
          <li>
            <strong>&quot;LCEL is a different runtime from RunnableSequence.&quot;</strong> The
            pipe is shorthand for a sequence.
          </li>
          <li>
            <strong>&quot;A lambda must call a model.&quot;</strong> Lambdas are for ordinary
            Python. Word count is the playlist example.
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
              <td>prompt2 cannot format the joke</td>
              <td>Parser missing, so prompt2 received an AIMessage</td>
              <td>
                Keep <code>prompt1, model, parser, prompt2, ...</code>
              </td>
            </tr>
            <tr>
              <td>Final joke chain prints only the explanation</td>
              <td>Sequence replaced the joke with the explanation</td>
              <td>Add RunnableParallel with a passthrough joke branch</td>
            </tr>
            <tr>
              <td>
                <code>result[&quot;tweet&quot;]</code> KeyError
              </td>
              <td>Branch key spelling differs</td>
              <td>Print <code>result.keys()</code> and match the dict you built</td>
            </tr>
            <tr>
              <td>Lambda never runs inside Parallel</td>
              <td>Passed a bare function in an older mental model and invoked wrong</td>
              <td>
                Wrap with <code>RunnableLambda(word_count)</code> as the playlist does
              </td>
            </tr>
            <tr>
              <td>Branch always summarizes</td>
              <td>Predicate uses the wrong input type, or threshold is too low</td>
              <td>Print <code>len(x.split())</code> inside a debug lambda first</td>
            </tr>
            <tr>
              <td>
                <code>AttributeError</code> inside a predicate
              </td>
              <td>Expected an object attribute on a string or dict</td>
              <td>Match the predicate to the actual type leaving the previous stage</td>
            </tr>
            <tr>
              <td>Import errors for RunnableSequence</td>
              <td>Mixed langchain vs langchain_core paths</td>
              <td>
                Use <code>from langchain_core.runnables import ...</code>
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Translate a pipe">
          Rewrite <code>prompt1 | model | parser | prompt2 | model | parser</code> with{' '}
          <code>RunnableSequence</code>.
        </Callout>
        <CodeBlock
          title="Solution 1"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableSequence

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)`}
          classification="Continuation"
        />

        <Callout type="exercise" title="Exercise 2 — Keep the report and the summary">
          The length branch currently returns either the summary or the original report. Change
          the long path so the caller receives both the original report and the summary.
        </Callout>
        <CodeBlock
          title="Solution 2"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableParallel

summarize = prompt2 | model | parser

long_path = RunnableParallel({
    "report": RunnablePassthrough(),
    "summary": summarize,
})

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, long_path),
    RunnablePassthrough(),
)`}
          classification="Continuation"
        />
        <p>
          When the report is long, the branch now returns{' '}
          <code>{`{"report": "...", "summary": "..."}`}</code>. When it is short, passthrough
          still returns the original string. If the caller needs one stable type, wrap the short
          path in a parallel dict as well.
        </p>

        <Callout type="exercise" title="Exercise 3 — Predict passthrough output">
          <code>joke_gen_chain</code> returns <code>&quot;AI walked into a bar.&quot;</code> and
          the explanation branch returns <code>&quot;The joke plays on ...&quot;</code>. What does{' '}
          <code>final_chain.invoke</code> return in the passthrough demo?
        </Callout>
        <p>
          <strong>Solution.</strong> A dict:{' '}
          <code>{`{"joke": "AI walked into a bar.", "explanation": "The joke plays on ..."}`}</code>.
        </p>

        <Callout type="exercise" title="Exercise 4 — Why word_count is a lambda">
          A teammate asks the model to &quot;also tell me the word count.&quot; Give two reasons
          the playlist uses <code>RunnableLambda(word_count)</code> instead.
        </Callout>
        <p>
          <strong>Solution.</strong> Python&apos;s <code>len(text.split())</code> is exact and
          cheap. The model can miscount, and a second model call would cost latency and money.
          The lambda also returns an <code>int</code>, which is the type later code expects.
        </p>

        <Callout type="tip" title="Next in the playlist">
          Document loaders start the RAG pipeline. The runnable habits from this page still apply:
          loaders, splitters, and retrievers all expose <code>invoke</code>, so they can join the
          same pipes.
        </Callout>
      </Section>

      <DocPager path="/runnables" />
    </article>
  )
}
