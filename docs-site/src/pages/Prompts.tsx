import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

export default function Prompts() {
  return (
    <>
      <DocHero
        kicker="Video 4 · Core Building Blocks"
        title="Prompts in LangChain"
        subtitle="Prompts are the instructions and context models see before they generate. Small wording changes can swing tone, format, and accuracy—so LangChain gives you templates, validation, and chain-friendly composition instead of fragile string concatenation."
        toc={[
          { id: 'what-are-prompts', label: 'What are prompts?' },
          { id: 'static-dynamic', label: 'Static vs dynamic' },
          { id: 'prompt-template', label: 'PromptTemplate vs f-strings' },
          { id: 'console-chat', label: 'Console chatbot' },
          { id: 'messages', label: 'Message types' },
          { id: 'chat-template', label: 'ChatPromptTemplate' },
          { id: 'placeholder', label: 'MessagesPlaceholder' },
          { id: 'invoke-styles', label: 'When to use what' },
        ]}
      />

      <Section id="what-are-prompts" title="What are prompts?">
        <p>
          A <strong>prompt</strong> is the input you send to a model to guide its output—questions,
          system rules, examples, and retrieved context all count.
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Text-based prompts',
              body: 'Pure text instructions—the main focus of this video and most RAG apps.',
            },
            {
              title: 'Multimodal prompts',
              body: 'Text combined with images, audio, or video for vision and multimodal chat models.',
            },
          ]}
        />
        <p>
          Because outputs are sensitive to phrasing, <strong>prompt engineering</strong> is its own
          discipline: structure beats clever one-liners when you need reliability in production.
        </p>
      </Section>

      <Section id="static-dynamic" title="Static vs dynamic prompts">
        <p>
          The playlist compares a research-paper summarizer built two ways. <strong>Static</strong>{' '}
          prompts let users type anything into one box and send it straight to{' '}
          <code>model.invoke()</code>. That freedom invites typos, vague paper names, and inconsistent
          instructions—more hallucinations and messy outputs.
        </p>
        <p>
          <strong>Dynamic</strong> prompts use a template with placeholders such as{' '}
          <code>{'{paper_input}'}</code>, <code>{'{style_input}'}</code>, and{' '}
          <code>{'{length_input}'}</code>. The UI exposes dropdowns (paper, explanation style, length);
          at runtime selected values fill the template so every request follows the same guardrails.
        </p>

        <FlowDiagram
          nodes={[
            { label: 'UI selections', tone: 'ink' },
            { label: 'PromptTemplate', tone: 'accent' },
            { label: 'Filled prompt', tone: 'warm' },
            { label: 'Chat model', tone: 'default' },
          ]}
          caption="Dynamic prompts: constrain user input, keep instructions consistent"
        />

        <CodeBlock
          title="Dynamic research summarizer template"
          code={`from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template(
    """Summarize the research paper: {paper_input}
Explain in a {style_input} style.
Target length: {length_input}.

Focus on main contributions and limitations. Do not invent citations."""
)

prompt = template.invoke({
    "paper_input": "Attention Is All You Need",
    "style_input": "Simple & Intuitive",
    "length_input": "Medium",
})
# pipe to model: template | model`}
        />
      </Section>

      <Section id="prompt-template" title="PromptTemplate vs Python f-strings">
        <p>
          You <em>could</em> build prompts with f-strings. LangChain templates earn their keep in real
          projects:
        </p>
        <ol>
          <li>
            <strong>Validation</strong> — <code>validate_template=True</code> checks placeholders match{' '}
            <code>input_variables</code> during development, not after deploy.
          </li>
          <li>
            <strong>Reusability</strong> — Save and load JSON: <code>template.save("t.json")</code>,{' '}
            <code>load_prompt("t.json")</code>.
          </li>
          <li>
            <strong>Ecosystem integration</strong> — Templates compose in LCEL:{' '}
            <code>chain = template | model</code> with one <code>chain.invoke({'{...}'})</code>.
          </li>
        </ol>

        <CodeBlock
          title="Save, load, and chain"
          code={`from langchain_core.prompts import PromptTemplate, load_prompt

template = PromptTemplate(
    input_variables=["topic", "emotion"],
    template="Write a short paragraph about {topic} in a {emotion} tone.",
    validate_template=True,
)
template.save("emotion_topic.json")

loaded = load_prompt("emotion_topic.json")
chain = loaded | model
print(chain.invoke({"topic": "monsoon rain", "emotion": "nostalgic"}).content)`}
        />
      </Section>

      <Section id="console-chat" title="Building a console chatbot (step by step)">
        <h3>Step 1: Naive loop</h3>
        <CodeBlock
          title="Infinite loop until exit"
          code={`while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        break
    result = model.invoke(user_input)
    print("AI:", result.content)`}
        />
        <Callout type="warn" title="Problem: no context">
          If you ask &quot;Which is greater: 2 or 0?&quot; and then &quot;Multiply the bigger number
          by 10,&quot; a stateless call forgets the answer was 2.
        </Callout>

        <h3>Fix 1: Keep a flat history list</h3>
        <CodeBlock
          title="Append user + assistant strings"
          code={`chat_history = []

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "exit":
        break
    chat_history.append(user_input)
    result = model.invoke(chat_history)  # still ambiguous roles
    chat_history.append(result.content)
    print("AI:", result.content)`}
        />

        <h3>Problem 2: unlabeled history</h3>
        <p>
          A flat list of strings does not tell the model who said what. The fix is typed{' '}
          <strong>messages</strong>.
        </p>
      </Section>

      <Section id="messages" title="LangChain message classes">
        <CodeBlock
          title="SystemMessage, HumanMessage, AIMessage"
          code={`from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me about LangChain."),
]
result = model.invoke(messages)
messages.append(AIMessage(content=result.content))`}
        />
      </Section>

      <Section id="chat-template" title="ChatPromptTemplate">
        <p>
          For multi-turn apps, <code>ChatPromptTemplate</code> builds message lists from role tuples.
        </p>
        <Callout type="warn" title="Common gotcha">
          Putting <code>{'{placeholders}'}</code> inside <code>SystemMessage(content="...")</code>{' '}
          objects directly in a template often <em>does not</em> substitute variables. Use{' '}
          <code>(role, template_string)</code> tuples instead.
        </Callout>

        <CodeBlock
          title="Working tuple syntax"
          code={`from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ("system", "You are a helpful {domain} expert."),
    ("human", "Explain in simple terms what {topic} is."),
])

prompt = chat_template.invoke({"domain": "cricket", "topic": "the doosra"})
chain = chat_template | model
print(chain.invoke({"domain": "cricket", "topic": "the doosra"}).content)`}
        />
      </Section>

      <Section id="placeholder" title="MessagesPlaceholder">
        <p>
          <code>MessagesPlaceholder</code> injects a variable-length list of prior messages—loaded from a
          database or session store—between fixed system instructions and the latest user turn.
        </p>
        <p>
          Example: a customer asks for a refund on day one, returns on day two with &quot;Where is my
          refund?&quot; Without history, the model has no order or case context.
        </p>

        <CodeBlock
          title="Support bot with chat history slot"
          code={`from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

chat_template = ChatPromptTemplate([
    ("system", "You are a helpful customer support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}"),
])

# chat_history: list of HumanMessage / AIMessage from your store
prompt = chat_template.invoke({
    "chat_history": chat_history,
    "query": "Where is my refund?",
})
result = model.invoke(prompt.to_messages())`}
        />
      </Section>

      <Section id="invoke-styles" title="How to choose an invoke style">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Call style</th>
              <th>Use case</th>
              <th>Static</th>
              <th>Dynamic</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Single message</td>
              <td>One-shot questions</td>
              <td>Plain string</td>
              <td><code>PromptTemplate</code></td>
            </tr>
            <tr>
              <td>List of messages</td>
              <td>Chatbots and assistants</td>
              <td><code>SystemMessage</code>, <code>HumanMessage</code>, <code>AIMessage</code></td>
              <td><code>ChatPromptTemplate</code> + <code>MessagesPlaceholder</code></td>
            </tr>
          </tbody>
        </table>

        <CodeBlock
          title="Full LCEL chat with history placeholder"
          code={`from langchain_core.output_parsers import StrOutputParser

support_chain = chat_template | model | StrOutputParser()

answer = support_chain.invoke({
    "chat_history": chat_history,
    "query": "Where is my refund?",
})`}
        />
      </Section>

      <DocPager path="/prompts" />
    </>
  )
}