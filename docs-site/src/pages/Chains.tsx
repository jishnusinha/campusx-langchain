import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'why-chains', label: 'Why chains?' },
  { id: 'story', label: 'Glue-code story' },
  { id: 'naive', label: 'Manual invoke chain' },
  { id: 'lcel', label: 'LCEL & pipes' },
  { id: 'simple', label: 'Simple chain' },
  { id: 'sequential', label: 'Sequential' },
  { id: 'parallel', label: 'Parallel' },
  { id: 'conditional', label: 'Conditional' },
  { id: 'dry-run', label: 'Dry runs' },
  { id: 'summary', label: 'Quick reference' },
  { id: 'mistakes', label: 'Misconceptions' },
  { id: 'troubleshoot', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function Chains() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Video 7 · Orchestration"
        title="Chains"
        subtitle="Every real LLM app is a sequence of small steps: prompt formatting, model calls, parsing, routing. Chains turn that glue code into declarative pipelines you invoke once, built with LangChain Expression Language (LCEL) and the pipe operator."
        toc={toc}
      />

      <Section id="why-chains" title="Why chains exist">
        <p>
          Before chains, you manually wired each step: call <code>prompt.invoke()</code>, pass the
          result into <code>llm.invoke()</code>, then dig out <code>result.content</code> and parse
          it. That works for a demo. Complex apps (report → summary → email, or retrieval →
          answer) become fragile and hard to read.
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
          caption="Arrow 1: you invoke once with a dict. Arrow 2: step 1 output becomes step 2 input. Arrow 3: the last stage returns the value you print or send to an API."
        />
        <Callout type="info" title="What you already know">
          This video builds on Models, Prompts, Structured Output, and Output Parsers. Video 8 goes
          deeper under the hood with <strong>Runnables</strong>, the interface that makes LCEL
          work.
        </Callout>
        <p>
          Intuition: a chain is a factory line. Raw material enters at the left. Each station does
          one job. You inspect the finished piece at the right. You can still open any station and
          run it alone; the line simply saves you from carrying parts by hand.
        </p>
      </Section>

      <Section id="story" title="Story: from one fact list to a study desk">
        <p>
          The playlist grows one skill at a time. First you want five facts about cricket. Then you
          want a long report on unemployment in India, compressed into five bullets. Then a study
          sheet: notes from one model, a quiz from another, merged into one document. Finally a
          support desk: positive feedback gets a thank-you, negative feedback gets an escalation
          reply.
        </p>
        <p>
          Those four jobs share a skeleton. Format a prompt, call a model, parse the reply, maybe
          repeat, maybe branch. Chains are how you write that skeleton so a teammate can read the
          pipeline in one expression.
        </p>
      </Section>

      <Section id="naive" title="Naive failure: hand-carried invoke calls">
        <p>
          Here is the simple-chain job written without LCEL. Every arrow is a variable you must
          name, type-check, and remember to unpack:
        </p>
        <CodeBlock
          title="Manual glue for five cricket facts"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-core langchain-openai
# Requires: OPENAI_API_KEY environment variable

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"],
)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
parser = StrOutputParser()

filled = prompt.invoke({"topic": "cricket"})   # prompt value
message = model.invoke(filled)                 # AIMessage
text = parser.invoke(message)                  # str
print(text)`}
          classification="Standalone — API Required"
        />
        <p>
          Three stations, three temporary variables. Now stretch the same style to the sequential
          job:
        </p>
        <CodeBlock
          title="Manual sequential report → summary"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

report_prompt = prompt1.invoke({"topic": "Unemployment in India"})
report_msg = model.invoke(report_prompt)
report_text = parser.invoke(report_msg)

summary_prompt = prompt2.invoke({"text": report_text})
summary_msg = model.invoke(summary_prompt)
summary_text = parser.invoke(summary_msg)
print(summary_text)`}
          classification="Continuation"
        />
        <p>
          The failure mode is ordinary human error. Someone passes <code>report_msg</code> into{' '}
          <code>prompt2</code> and forgets the parser. Someone reuses <code>result</code> and
          overwrites the report before the summary runs. Someone adds a third model call and copies
          the block again. Chains exist so the handoff is the default, written once as{' '}
          <code>|</code>.
        </p>
      </Section>

      <Section id="lcel" title="LangChain Expression Language (LCEL)">
        <p>
          LCEL is LangChain&apos;s declarative syntax for chains. You compose Runnables with the
          pipe operator <code>|</code>, read left to right like a Unix pipeline:
        </p>
        <CodeBlock
          title="The canonical three-step chain"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

chain = prompt | model | parser`}
          classification="Continuation"
        />
        <p>
          Each piece (prompt template, chat model, output parser) is a <strong>Runnable</strong>{' '}
          with the same methods: <code>invoke</code>, <code>batch</code>, <code>stream</code>. They
          snap together because they share that interface.
        </p>
        <p>
          How to read the pipe: take the output of the left runnable and feed it as the input of
          the right runnable. <code>prompt | model</code> means &quot;format, then generate.&quot;{' '}
          <code>prompt | model | parser</code> means &quot;format, generate, then unwrap.&quot;
        </p>
        <p>
          Python detail: <code>|</code> calls <code>__or__</code> on the left object. LangChain
          overloads that operator so <code>prompt | model</code> builds a sequence runnable. You
          can still write <code>RunnableSequence(prompt, model, parser)</code>; LCEL is the short
          spelling of the same idea. The next video covers that spelling in depth.
        </p>
        <p>
          To visualize any chain, LangChain can print an ASCII graph of the pipeline. This is handy
          when debugging parallel branches or conditional routes:
        </p>
        <CodeBlock code={`chain.get_graph().print_ascii()`}
          language="text"
          classification="Illustrative Excerpt"
        />
        <p>
          The playlist ends every chain script with that graph print. After you build a pipe, run
          it once and confirm the boxes match the diagram in your head.
        </p>
      </Section>

      <Section id="simple" title="Simple chain">
        <p>
          <strong>Goal:</strong> take a topic from the user (e.g. &quot;cricket&quot;) and return
          five interesting facts as a plain string.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'PromptTemplate', tone: 'default' },
            { label: 'ChatOpenAI', tone: 'accent' },
            { label: 'StrOutputParser', tone: 'warm' },
          ]}
          caption="prompt | model | parser. Arrow 1: dict in, prompt value out. Arrow 2: prompt in, AIMessage out. Arrow 3: message in, string out."
        />
        <CodeBlock
          title="simple_chain.py"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-openai langchain-core
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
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
          classification="Standalone — API Required"
        />

        <h3>Line-by-line</h3>
        <ol>
          <li>
            <code>load_dotenv()</code> reads <code>OPENAI_API_KEY</code> from a local{' '}
            <code>.env</code> file so the key stays out of source.
          </li>
          <li>
            <code>PromptTemplate(...)</code> stores the sentence with a <code>{'{topic}'}</code>{' '}
            hole. <code>input_variables=[&quot;topic&quot;]</code> documents that hole.
          </li>
          <li>
            <code>ChatOpenAI()</code> builds the chat model. With no model name, the installed
            package default is used; pin <code>model=&quot;gpt-4o-mini&quot;</code> when you need
            reproducible demos.
          </li>
          <li>
            <code>StrOutputParser()</code> will later pull <code>.content</code> off the message.
          </li>
          <li>
            <code>prompt | model | parser</code> builds the chain. No API call happens yet.
          </li>
          <li>
            <code>chain.invoke({`{"topic": "cricket"}`})</code> runs all three stages. The dict
            keys must match the prompt placeholders.
          </li>
        </ol>

        <h3>Intermediate values for topic = cricket</h3>
        <ol>
          <li>
            After <code>prompt</code>: a prompt value whose text is &quot;Generate 5 interesting
            facts about cricket&quot;.
          </li>
          <li>
            After <code>model</code>: <code>AIMessage(content=&quot;1. Cricket is ...&quot;)</code>.
          </li>
          <li>
            After <code>parser</code>: the plain string of five facts. That string is{' '}
            <code>result</code>.
          </li>
        </ol>
        <Callout type="tip" title="Design rationale">
          End the chain with a parser when the caller wants a string. Leave the parser off when
          the caller needs token usage or the raw <code>AIMessage</code>.
        </Callout>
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
          caption="Linear multi-LLM pipeline. The arrow between the two boxes carries a string: the full report. prompt2 fills the text placeholder with that string."
        />
        <CodeBlock
          title="sequential_chain.py"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-core
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import ChatOpenAI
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
          classification="Standalone — API Required"
        />
        <Callout type="tip">
          The middle <code>parser</code> turns the AIMessage into a string so <code>prompt2</code>{' '}
          can inject it as <code>{'{text}'}</code>. Without a parser, the next prompt would receive
          a message object, and template formatting would fail.
        </Callout>

        <h3>Why prompt2 can accept a bare string</h3>
        <p>
          <code>prompt2</code> has exactly one input variable, <code>text</code>. When LCEL hands
          it a string, LangChain maps that string onto the single placeholder. If{' '}
          <code>prompt2</code> needed two variables, the previous stage would have to return a
          dict with both keys.
        </p>

        <h3>Stage-by-stage dry run</h3>
        <ol>
          <li>
            Invoke input: <code>{`{"topic": "Unemployment in India"}`}</code>.
          </li>
          <li>
            <code>prompt1</code> → &quot;Generate a detailed report on Unemployment in India&quot;.
          </li>
          <li>
            <code>model</code> → AIMessage with a long report.
          </li>
          <li>
            <code>parser</code> → report string, maybe 400–800 words.
          </li>
          <li>
            <code>prompt2</code> → &quot;Generate a 5 pointer summary from the following text: …report…&quot;.
          </li>
          <li>
            <code>model</code> → AIMessage with five bullets.
          </li>
          <li>
            <code>parser</code> → the summary string you print.
          </li>
        </ol>
        <p>
          Parameter rationale: two prompt templates, one shared model, one shared parser. Sharing
          is safe here because both calls want the same model settings. If the summary needed a
          cheaper model, you would construct <code>model_summary</code> and write{' '}
          <code>prompt2 | model_summary | parser</code>.
        </p>
      </Section>

      <Section id="parallel" title="Parallel chain">
        <p>
          Sometimes two tasks should run on the <em>same</em> input at once: notes and a quiz from
          one long document, or a tweet and a LinkedIn post from one topic.{' '}
          <code>RunnableParallel</code> runs branches concurrently and returns a{' '}
          <strong>dictionary</strong> keyed by branch name.
        </p>
        <p>
          <strong>Goal:</strong> from a technical article (e.g. scikit-learn SVM docs), generate
          simple study notes with OpenAI, a five-question quiz with Anthropic, then merge both
          into one document with a third prompt.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Long text dict', tone: 'ink' },
            { label: 'notes branch', tone: 'default' },
            { label: 'quiz branch', tone: 'accent' },
            { label: 'merge prompt', tone: 'warm' },
          ]}
          caption="The first arrow fans out: both branches receive a dict with key text. Each branch returns a string. RunnableParallel packs those strings into a dict with keys notes and quiz. The merge prompt reads both keys."
        />
        <CodeBlock
          title="parallel_chain.py (core structure)"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-anthropic langchain-core
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

svm_page_text = "Support vector machines find a maximum-margin boundary between classes."

from langchain_openai import ChatOpenAI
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
          classification="Standalone — API Required"
        />

        <h3>The playlist article text</h3>
        <p>
          The official script stores the SVM excerpt in a triple-quoted string and invokes with{' '}
          <code>{`{"text": text}`}</code>. Keep a real paragraph handy when you run this; a
          one-line stub starves both branches.
        </p>
        <CodeBlock
          title="svm_page_text from parallel_chain.py"
          code={`# Classification: Standalone — Offline
# Install: No external packages required.

svm_page_text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:
Effective in high dimensional spaces.
Still effective in cases where number of dimensions is greater than the number of samples.
Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.
Versatile: different Kernel functions can be specified for the decision function.

The disadvantages of support vector machines include:
If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.
SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation.
"""`}
          classification="Standalone — Offline"
        />

        <h3>What RunnableParallel returns</h3>
        <p>
          After <code>parallel_chain.invoke({`{"text": svm_page_text}`})</code> you hold a dict:
        </p>
        <CodeBlock
          title="Intermediate dict after the parallel stage"
          language="json"
          code={`{
  "notes": "SVMs are supervised models for classification, regression, and outliers...",
  "quiz": "Q1: What is a support vector? A1: ..."
}`}
        />
        <p>
          That dict is exactly what <code>prompt3</code> needs, because <code>prompt3</code>{' '}
          declares <code>input_variables=[&quot;notes&quot;, &quot;quiz&quot;]</code>. The keys of
          the parallel dict and the placeholders of the merge prompt must match. Rename{' '}
          <code>&quot;notes&quot;</code> to <code>&quot;note&quot;</code> and the merge step
          raises a missing-variable error.
        </p>
        <p>
          The playlist then writes <code>merge_chain = prompt3 | model1 | parser</code> and{' '}
          <code>chain = parallel_chain | merge_chain</code>. That is the same pipe as{' '}
          <code>parallel_chain | prompt3 | model1 | parser</code>, split across two names so the
          merge half can be reused.
        </p>
        <p>
          Design rationale for two providers: the video shows that branches may use different
          models. Notes can come from OpenAI while the quiz comes from Anthropic. Both branches
          still speak strings, so the merge prompt stays provider-agnostic.
        </p>
        <Callout type="warn" title="Model name matters">
          In the playlist demo, an outdated Anthropic model id returned a 404. Pin a current model
          string from the provider&apos;s docs when you run parallel chains in production. The
          official repo currently shows <code>claude-3-7-sonnet-20250219</code>; always confirm
          the id is still served.
        </Callout>
        <Callout type="info" title="Import path in the notebook">
          The CampusX script imports <code>RunnableParallel</code> from{' '}
          <code>langchain.schema.runnable</code>. New code can use{' '}
          <code>langchain_core.runnables</code>. Both names refer to the same primitive.
        </Callout>
      </Section>

      <Section id="conditional" title="Conditional chain">
        <p>
          Not every user input should follow the same path. Product feedback might need a
          thank-you reply when sentiment is positive and an escalation template when it is
          negative. <code>RunnableBranch</code> is LangChain&apos;s <code>if / elif / else</code>.
        </p>
        <p>
          <strong>Step 1 — reliable classification.</strong> A plain string parser is risky: the
          model might return &quot;The sentiment is negative&quot; instead of exactly{' '}
          <code>negative</code>, breaking your lambdas. Use <code>PydanticOutputParser</code> with{' '}
          <code>Literal[&quot;positive&quot;, &quot;negative&quot;]</code> for a typed, parseable
          label.
        </p>
        <CodeBlock
          title="Structured sentiment"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install pydantic langchain-core

from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the customer feedback"
    )

parser2 = PydanticOutputParser(pydantic_object=Feedback)
classifier_chain = prompt1 | model | parser2`}
          classification="Continuation"
        />

        <h3>Full classifier prompt from the playlist</h3>
        <p>
          The compressed snippet above assumes <code>prompt1</code> already exists. Here is the
          official template. Format instructions travel as a partial variable, same pattern as the
          parsers video.
        </p>
        <CodeBlock
          title="prompt1 for classification"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import PromptTemplate

prompt1 = PromptTemplate(
    template=(
        "Classify the sentiment of the following feedback text "
        "into positive or negative\\n{feedback}\\n{format_instruction}"
    ),
    input_variables=["feedback"],
    partial_variables={"format_instruction": parser2.get_format_instructions()},
)

classifier_chain = prompt1 | model | parser2
parsed = classifier_chain.invoke({"feedback": "This is a beautiful phone"})
# parsed is a Feedback object, e.g. Feedback(sentiment="positive")`}
          classification="Continuation"
        />
        <p>
          Intermediate value: <code>classifier_chain</code> returns a <code>Feedback</code>{' '}
          instance. The branch lambdas read <code>x.sentiment</code>. That attribute access is why
          the parser must return a Pydantic object. A dict would need{' '}
          <code>x[&quot;sentiment&quot;]</code>.
        </p>

        <p>
          <strong>Step 2 — branch on the parsed object.</strong> Each tuple is{' '}
          <code>(condition, runnable)</code>. The last argument is the default branch, often
          wrapped in <code>RunnableLambda</code> for a fallback message.
        </p>
        <CodeBlock
          title="conditional_chain.py"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableBranch, RunnableLambda

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt2 | model | parser),
    (lambda x: x.sentiment == "negative", prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment"),
)

chain = classifier_chain | branch_chain
print(chain.invoke({"feedback": "This is a beautiful phone"}))`}
          classification="Continuation"
        />
        <FlowDiagram
          nodes={[
            { label: 'Feedback text', tone: 'ink' },
            { label: 'Classifier', tone: 'default' },
            { label: 'Branch', tone: 'accent' },
            { label: 'One response path', tone: 'warm' },
          ]}
          caption="Arrow 1: raw feedback dict. Arrow 2: classifier returns Feedback(sentiment=...). Arrow 3: exactly one predicate matches. Arrow 4: only that reply chain runs."
        />

        <h3>The reply prompts, and a handoff you must notice</h3>
        <p>
          The playlist defines two reply templates that expect the original feedback string:
        </p>
        <CodeBlock
          title="prompt2 and prompt3"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import PromptTemplate

prompt2 = PromptTemplate(
    template="Write an appropriate response to this positive feedback\\n{feedback}",
    input_variables=["feedback"],
)
prompt3 = PromptTemplate(
    template="Write an appropriate response to this negative feedback\\n{feedback}",
    input_variables=["feedback"],
)`}
          classification="Standalone — Offline"
        />
        <p>
          After classification, the branch receives a <code>Feedback</code> object. That object
          has <code>sentiment</code>. It does not have the original sentence. The lambdas can still
          route, because they only read <code>x.sentiment</code>. The reply prompt, however, wants{' '}
          <code>{'{feedback}'}</code>.
        </p>
        <p>
          Teach this as a type-handoff problem, then fix it by carrying the original text forward.
          One clear pattern: classify in parallel with a passthrough of the raw string, then
          branch, then rebuild the dict the reply prompt expects.
        </p>
        <CodeBlock
          title="Working handoff: keep the original feedback text"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

keep_text_and_label = RunnableParallel({
    "feedback": lambda x: x["feedback"],
    "label": classifier_chain,
})

def as_prompt_input(bundle):
    return {"feedback": bundle["feedback"]}

positive_reply = RunnableLambda(as_prompt_input) | prompt2 | model | parser
negative_reply = RunnableLambda(as_prompt_input) | prompt3 | model | parser

branch_chain = RunnableBranch(
    (lambda x: x["label"].sentiment == "positive", positive_reply),
    (lambda x: x["label"].sentiment == "negative", negative_reply),
    RunnableLambda(lambda x: "could not find sentiment"),
)

chain = keep_text_and_label | branch_chain
print(chain.invoke({"feedback": "This is a beautiful phone"}))`}
          classification="Continuation"
        />
        <p>
          Dry-run this working version. Invoke input is{' '}
          <code>{`{"feedback": "This is a beautiful phone"}`}</code>. The parallel stage returns{' '}
          <code>{`{"feedback": "This is a beautiful phone", "label": Feedback(sentiment="positive")}`}</code>.
          The first predicate is true, so <code>positive_reply</code> runs.{' '}
          <code>as_prompt_input</code> rebuilds <code>{`{"feedback": "This is a beautiful phone"}`}</code>,
          prompt2 fills the thank-you template, the model writes the reply, and the parser returns
          a string.
        </p>
        <p>
          Predicate order matters. <code>RunnableBranch</code> tests pairs from top to bottom and
          runs the first match. Put the default runnable last, with no predicate tuple.
        </p>
        <Callout type="mistake" title="Playlist typo to ignore">
          The official classifier template writes &quot;postive&quot;. Use the correctly spelled
          word &quot;positive&quot; so the instruction matches the Literal values.
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry runs across the four chain shapes">
        <h3>Simple</h3>
        <p>
          <code>{`{"topic": "cricket"}`}</code> → prompt text → AIMessage → five-fact string.
        </p>
        <h3>Sequential</h3>
        <p>
          <code>{`{"topic": "Unemployment in India"}`}</code> → report prompt → report message →
          report string → summary prompt → summary message → five-bullet string.
        </p>
        <h3>Parallel</h3>
        <p>
          <code>{`{"text": svm_page_text}`}</code> fans out. Notes branch returns a string. Quiz
          branch returns a string. Parallel stage returns <code>{`{"notes": "...", "quiz": "..."}`}</code>.
          Merge prompt fills both holes. Final parser returns one study-sheet string.
        </p>
        <h3>Conditional</h3>
        <p>
          Positive phone feedback becomes <code>Feedback(sentiment=&quot;positive&quot;)</code>,
          then the thank-you path. A complaint becomes the negative path. If a future schema
          allowed <code>neutral</code> and a lambda forgot that case, the default{' '}
          <code>RunnableLambda</code> would return <code>&quot;could not find sentiment&quot;</code>.
        </p>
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
              body: 'get_graph().print_ascii() surfaces hidden parallel or branch nodes, especially after you merge RunnableParallel with a merge prompt.',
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

      <Section id="mistakes" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;The pipe calls the model immediately.&quot;</strong>{' '}
            <code>prompt | model | parser</code> builds a chain. <code>invoke</code> runs it.
          </li>
          <li>
            <strong>&quot;I can pipe a prompt straight into the next prompt.&quot;</strong> A
            prompt returns a prompt value. The next prompt usually wants a dict or a string from a
            parser.
          </li>
          <li>
            <strong>&quot;RunnableParallel returns a list.&quot;</strong> It returns a dict keyed
            by the names you chose.
          </li>
          <li>
            <strong>&quot;Both branch arms run, then I pick one.&quot;</strong> Only the first
            matching arm runs. That saves a model call.
          </li>
          <li>
            <strong>&quot;String sentiment is fine for routing.&quot;</strong> Models paraphrase.
            Parse to a Literal before you branch.
          </li>
          <li>
            <strong>&quot;ChatOpenAI() always means the same snapshot.&quot;</strong> Defaults
            change. Pin the model id in tutorials and production.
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
              <td>Missing variable <code>topic</code></td>
              <td>Invoked with a string, or used the wrong key</td>
              <td>
                Call <code>chain.invoke({`{"topic": "cricket"}`})</code>
              </td>
            </tr>
            <tr>
              <td>prompt2 fails after the first model</td>
              <td>Forgot the middle <code>StrOutputParser</code></td>
              <td>
                Write <code>prompt1 | model | parser | prompt2 | model | parser</code>
              </td>
            </tr>
            <tr>
              <td>Merge prompt missing <code>notes</code> or <code>quiz</code></td>
              <td>Parallel dict keys do not match placeholders</td>
              <td>Use the same names in RunnableParallel and prompt3</td>
            </tr>
            <tr>
              <td>Anthropic 404</td>
              <td>Stale model id</td>
              <td>Copy a current id from Anthropic docs</td>
            </tr>
            <tr>
              <td>
                <code>AttributeError: sentiment</code> in a branch lambda
              </td>
              <td>Classifier returned a string or dict</td>
              <td>End the classifier with PydanticOutputParser, or read dict keys</td>
            </tr>
            <tr>
              <td>Reply prompt missing <code>feedback</code></td>
              <td>Branch received only the Feedback object</td>
              <td>Carry the original text with RunnableParallel / passthrough</td>
            </tr>
            <tr>
              <td>ASCII graph looks linear when you expected a fan-out</td>
              <td>RunnableParallel never entered the pipe</td>
              <td>
                Assign <code>parallel_chain | merge_chain</code> and print the graph again
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Insert the missing parser">
          A student writes <code>prompt1 | model | prompt2 | model | parser</code> for the
          unemployment summary. Where does it break, and what is the repaired pipe?
        </Callout>
        <p>
          <strong>Solution.</strong> It breaks at <code>prompt2</code>, which receives an
          AIMessage. Repair:{' '}
          <code>prompt1 | model | parser | prompt2 | model | parser</code>.
        </p>

        <Callout type="exercise" title="Exercise 2 — Predict the parallel return type">
          You invoke <code>parallel_chain</code> alone, before the merge prompt. What Python type
          comes back, and which two keys does the playlist use?
        </Callout>
        <p>
          <strong>Solution.</strong> A <code>dict</code> with keys <code>notes</code> and{' '}
          <code>quiz</code>. Each value is a string because each branch ends in{' '}
          <code>StrOutputParser</code>.
        </p>

        <Callout type="exercise" title="Exercise 3 — Route a complaint">
          Feedback text: &quot;The screen cracked on day two.&quot; Walk through classifier output,
          which predicate matches, and which prompt runs.
        </Callout>
        <p>
          <strong>Solution.</strong> The classifier should return{' '}
          <code>Feedback(sentiment=&quot;negative&quot;)</code>. The positive lambda is false. The
          negative lambda is true, so <code>prompt3 | model | parser</code> writes the escalation
          reply. The default lambda stays unused.
        </p>

        <Callout type="exercise" title="Exercise 4 — Why Literal beats a raw string">
          The classifier returns the string <code>&quot;The sentiment is positive.&quot;</code> and
          the lambda checks <code>x == &quot;positive&quot;</code>. What happens, and how does the
          playlist prevent it?
        </Callout>
        <p>
          <strong>Solution.</strong> The equality check fails, the negative check also fails, and
          the default branch returns &quot;could not find sentiment&quot;. The playlist parses
          into <code>Feedback</code> with <code>Literal[&quot;positive&quot;, &quot;negative&quot;]</code>{' '}
          so the lambda reads a clean label.
        </p>
      </Section>

      <DocPager path="/chains" />
    </article>
  )
}
