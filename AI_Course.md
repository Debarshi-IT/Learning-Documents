# AI, NLP, CNN, Deep Learning, LangChain, and LangGraph: The Complete Master Guide

> [!IMPORTANT]
> **The Paradigm Shift**: Traditional software engineering defines rules to process data. Machine learning infers rules from data. **Deep Learning** structures these algorithms into layers of artificial neural networks that learn hierarchical representations of data (e.g., detecting edges, then shapes, then objects in an image). **Agentic AI** takes these models and embeds them into loop-based execution graphs that can use tools and make autonomous decisions.

---

## ⏱️ Part 1: The Comprehensive Master Roadmap
If you have the time to learn this field properly, structure your studies sequentially. Do not skip the fundamentals of backpropagation and tensor dimensional alignment, as they are the keys to debugging advanced architectures.

```mermaid
graph TD
    Foundations[Weeks 1-2: Foundations & PyTorch Math] --> CNN[Weeks 3-4: Convolutions & Computer Vision]
    CNN --> RNN[Weeks 5-6: Sequential Data & Traditional NLP]
    RNN --> Transformers[Weeks 7-8: Attention & Custom Transformers]
    Transformers --> Agentic[Weeks 9-10: LangChain & LangGraph Agents]
```

### Roadmap Overview:
1. [**Weeks 1–2: Deep Learning Foundations**](#-weeks-12-deep-learning-foundations)
2. [**Weeks 3–4: Computer Vision (CNNs)**](#-weeks-34-computer-vision-cnns)
3. [**Weeks 5–6: Traditional NLP & Sequential Networks**](#-weeks-56-traditional-nlp--sequential-networks)
4. [**Weeks 7–8: The Attention Mechanism & Transformers**](#-weeks-78-the-attention-mechanism--transformers)
5. [**Weeks 9–10: Agentic AI & LLM Orchestration**](#-weeks-910-agentic-ai--llm-orchestration)
6. [**Appendix: Classical AI Search & Reinforcement Learning**](#-appendix-classical-ai-search--reinforcement-learning)

---

## 🚫 What to Ignore Completely
To avoid learning fatigue, ignore these topics until you have fully completed the roadmap:
1. **Writing Custom Optimizers from Scratch**: Focus on using standard optimizers like Adam and AdamW. The mathematics of custom optimization is a research-level task.
2. **Old Sequential Architectures (e.g., GRUs, Bi-directional LSTMs for generation)**: LSTMs are useful to understand sequence processing, but for generation and complex modeling, Transformers are the undisputed standard.
3. **Training Large Models from Scratch**: Never try to train a BERT or Llama model from scratch. You do not have the compute resources. Learn how to fine-tune pre-trained models using adapters like LoRA and QLoRA.
4. **Non-Graph Agent Architectures**: Avoid writing manual, complex state loops using nested `if/else` statements for LLM tools. Use graph orchestration frameworks like LangGraph to maintain clean, scalable execution states.

---

## 🎯 The One Golden Exercise
Completing this exercise puts you ahead of 70% of practitioners because most people use pre-built model pipelines (like Hugging Face) without understanding how self-attention routes context. You will build a character-level **Generative Pre-trained Transformer (mini-GPT)** from scratch in PyTorch, train it on text, and write a generative decoding loop.

*(The complete code for this exercise is located in [Weeks 7–8: The Attention Mechanism & Transformers](#the-golden-project-mini-gpt-implementation)).*

---

## 🛠️ Weeks 1–2: Deep Learning Foundations

### 1. Mathematical Underpinnings
Neural networks are composed of nodes organized into layers. Inputs are passed through weights, added to biases, and routed through activation functions to compute the output.

#### Linear Layer Formula:
$$z = W \cdot x + b$$
Where:
* $W$ is the weight matrix.
* $x$ is the input tensor.
* $b$ is the bias vector.
* $z$ is the pre-activation value.

#### Backpropagation:
Backpropagation uses the **chain rule** of calculus to compute the derivative of the loss function with respect to each weight in the network. This gradient ($\frac{\partial L}{\partial W}$) indicates the direction of steepest ascent. The optimizer updates the weights in the opposite direction (gradient descent):
$$W_{\text{new}} = W_{\text{old}} - \eta \frac{\partial L}{\partial W}$$
Where $\eta$ is the learning rate.

---

### 2. Loss Functions
Loss functions measure the error between the network's prediction ($\hat{y}$) and the true target ($y$).

#### Mean Squared Error (MSE) - For Regression:
$$\text{MSE} = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2$$

#### Binary Cross-Entropy (BCE) - For Binary Classification:
$$\text{BCE} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

#### Categorical Cross-Entropy - For Multi-Class Classification:
$$\text{CCE} = -\sum_{c=1}^C y_c \log(\hat{y}_c)$$

---

### 3. Activation Functions
Activation functions inject non-linearity into the network, allowing it to learn complex, non-linear boundaries.

* **Sigmoid**: Maps inputs to a range between 0 and 1. Ideal for binary classification.
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
* **Tanh**: Maps inputs to a range between -1 and 1. Zero-centered, which aids optimizer convergence.
  $$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$$
* **ReLU (Rectified Linear Unit)**: Replaces negative values with zero. Prevents vanishing gradients.
  $$\text{ReLU}(z) = \max(0, z)$$
* **LeakyReLU**: Prevents the "dying ReLU" problem by allowing a tiny, non-zero gradient for negative values.
  $$\text{LeakyReLU}(z) = \max(\alpha z, z) \quad \text{where } \alpha \approx 0.01$$
* **Softmax**: Normalizes logits into a probability distribution over multiple output classes.
  $$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

---

### 4. Optimizers
* **SGD (Stochastic Gradient Descent)**: Updates parameters using a single sample or batch gradient.
* **RMSprop**: Scale the learning rate by a running average of the magnitudes of recent gradients.
* **Adam (Adaptive Moment Estimation)**: Combines momentum (running average of gradients) and scaling (running average of squared gradients) for adaptive parameter updates.

---

### 5. Regularization Techniques
* **Dropout**: Randomly sets a percentage of node activations to zero during training to reduce dependency co-adaptation.
* **Batch Normalization**: Normalizes inputs to each layer across a batch, stabilizing activation distributions.

---

### Code Example: Feed-Forward Network with Regularization
```python
import torch
import torch.nn as nn
import torch.optim as optim

class StandardANN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # Defining layer blocks containing Batch Normalization and Dropout
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.out_layer = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return self.out_layer(x)

# Initialization and parameters setup
model = StandardANN(input_dim=20, hidden_dim=128, output_dim=1)
criterion = nn.BCEWithLogitsLoss() # Combines Sigmoid layer and BCE loss
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5) # L2 regularization added via weight_decay
```

---

## 🖼️ Weeks 3–4: Computer Vision (CNNs)

### 1. Core Mechanics
Convolutional Neural Networks (CNNs) process spatial data by sliding a small weight matrix (kernel) across the input dimensions, maintaining spatial correlations while reducing the total number of parameters.

#### Hyperparameters:
* **Kernel (Filter) Size**: The dimensions of the receptive sliding window (typically $3 \times 3$ or $5 \times 5$).
* **Stride**: The step size of the moving window.
* **Padding**: Adding border pixels (typically zeros) to prevent dimensional shrinkage at the edges.

#### Output Dimension Formula:
$$O = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$
Where:
* $W$ is the input width/height.
* $K$ is the kernel size.
* $P$ is the padding.
* $S$ is the stride.

---

### 2. Downsampling & Residual Skip Connections
* **Max Pooling**: Downsamples feature maps by extracting the maximum value within a window (e.g., $2 \times 2$ MaxPool cuts height and width in half).
* **Residual Connections (ResNet)**: Introduces a shortcut path that adds the original input back to the output of a convolutional block. This prevents **vanishing gradients** in deep networks by allowing gradients to flow directly through the skip pathway.

---

### Code Example: Residual Convolutional Block
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Dimension adjustment shortcut for skip connection if channel sizes change
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += residual # Add input shortcut back
        return F.relu(out)
```

---

## 📝 Weeks 5–6: Traditional NLP & Sequential Networks

### 1. Text Preprocessing & Representations
* **Tokenization**: Splitting text sequences into tokens (words, subwords, or characters).
* **TF-IDF (Term Frequency-Inverse Document Frequency)**: A statistical measure evaluating how relevant a word is to a document in a collection.
* **Embeddings (Word2Vec / GloVe)**: Map words to dense vectors in a continuous space, capturing semantic relationships.

---

### 2. Sequential Architectures (RNN & LSTM)
* **Recurrent Neural Networks (RNN)**: Maintain a hidden state ($h_t$) to process sequential data, but fail on long sequences due to gradient vanishing/explosion.
* **LSTM (Long Short-Term Memory)**: Solves long-term dependency problems using a cell state ($C_t$) regulated by three multiplicative gates.

#### LSTM Gate Equations:
1. **Forget Gate ($f_t$)**: Controls how much of the past cell state to discard.
   $$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$
2. **Input Gate ($i_t$)**: Decides which new information to store in the cell state.
   $$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
   $$\tilde{C}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c)$$
3. **Cell State Update ($C_t$)**: Computes the new cell state.
   $$C_t = f_t * C_{t-1} + i_t * \tilde{C}_t$$
4. **Output Gate ($o_t$)**: Determines the next hidden state.
   $$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
   $$h_t = o_t * \tanh(C_t)$$

---

### Code Example: LSTM Classifier
```python
import torch
import torch.nn as nn

class LSTMTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # batch_first=True makes input shape (batch, seq, feature)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, text):
        # text: (batch_size, sequence_length)
        embedded = self.embedding(text) # (batch_size, seq_len, embed_dim)
        
        # lstm_out: (batch_size, seq_len, hidden_dim)
        # hidden state: (num_layers, batch_size, hidden_dim)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Extract the final hidden state of the last layer
        final_hidden = hidden[-1]
        return self.fc(final_hidden)
```

---

## ⚡ Weeks 7–8: The Attention Mechanism & Transformers

### 1. The Attention Mechanism
Instead of sequentially routing states, the Attention Mechanism allows the model to compute context representations by dynamically attending to all tokens simultaneously.

#### Attention Calculation steps:
1. Project inputs into Queries ($Q$), Keys ($K$), and Values ($V$) using weight matrices.
2. Compute similarity scores using scaled dot-product:
   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
   Where $d_k$ is the dimensionality of the keys (used as a scaling factor to prevent large values in the dot product from pushing the softmax into regions with small gradients).

---

### Code Example: Multi-Head Attention from Scratch
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttentionScratch(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        B, T, C = q.shape # Batch size, Sequence length, Channel dimensions
        
        # Linear projections and reshape to (B, T, Heads, HeadDim) -> Transpose to (B, Heads, T, HeadDim)
        q = self.q_linear(q).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(k).view(B, k.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(v).view(B, v.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product calculation: (B, Heads, T, HeadDim) x (B, Heads, HeadDim, T) -> (B, Heads, T, T)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        weights = F.softmax(scores, dim=-1)
        # Context extraction: (B, Heads, T, T) x (B, Heads, T, HeadDim) -> (B, Heads, T, HeadDim)
        context = weights @ v
        
        # Concatenate heads and project output
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out_proj(context)
```

---

### The Golden Project: Mini-GPT Implementation
This script defines a character-level decoder-only Transformer from scratch. It builds custom causal self-attention heads, stacks transformer blocks with layer normalization and skip connections, and runs a complete training and generation loop.

```python
# Save this file as mini_gpt.py and run it using python
import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters
batch_size = 32
block_size = 64 # Maximum context length
max_iters = 1000
eval_interval = 200
learning_rate = 1e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_embd = 32
n_head = 4
n_layer = 2
dropout = 0.1

# Toy Corpus setup
text = "hello world! welcome to deep learning, artificial intelligence, and natural language processing."
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Encoding conversions
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Split train & validation datasets
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data_split = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i+block_size] for i in ix])
    y = torch.stack([data_split[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # Causal mask
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# Training configuration
model = MiniGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if iter % eval_interval == 0:
        print(f"step {iter}: train loss {loss.item():.4f}")

context = torch.zeros((1, 1), dtype=torch.long, device=device)
print("\nGeneration Output:")
print(decode(model.generate(context, max_new_tokens=60)[0].tolist()))
```

---

## 🔗 Weeks 9–10: Agentic AI & LLM Orchestration

### 1. LangChain (LLM Pipelines & LCEL)
LangChain abstracts LLMs, prompt templates, vector databases, and memory into reusable objects. It uses **LCEL** (LangChain Expression Language) to declare relationships between components using the pipe operator (`|`).

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 1. Setup Context Memory DB
embeddings = OpenAIEmbeddings()
vectorstore = DocArrayInMemorySearch.from_texts(
    ["A* pathfinding calculates paths using f(n) = g(n) + h(n).", "LangGraph runs stateful agents."],
    embedding=embeddings
)
retriever = vectorstore.as_retriever()

# 2. Define System Prompts and chain
template = "Answer the question using only context:\nContext: {context}\nQuestion: {question}"
prompt = ChatPromptTemplate.from_template(template)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# LCEL Pipeline assembly
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
```

---

### 2. LangGraph (Stateful Cyclic Agent Nodes)
LangGraph allows you to construct multi-actor workflows containing loops (cycles) by framing the agent as a state machine.

* **State**: A shared memory structure containing current message arrays.
* **Nodes**: Python functions representing steps that evaluate state, invoke tools, or call models.
* **Edges**: Routing pathways that transfer execution context between nodes based on conditional rules.

```mermaid
graph TD
    START --> AgentNode[Agent Node: Consult LLM]
    AgentNode --> Router{Conditional Edge Router}
    Router -- Tool Requested --> ToolNode[Tool Execution Node]
    ToolNode --> AgentNode
    Router -- Answer Complete --> END
```

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI

@tool
def calculate_area(width: float, height: float) -> float:
    """Calculates the area of a rectangle."""
    return width * height

tools = [calculate_area]
tool_node = ToolNode(tools)

class AgentState(TypedDict):
    # state containing list of messages appended over time
    messages: Annotated[list[BaseMessage], add_messages]

model = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)

def call_agent(state: AgentState):
    """Consult model using current state messages."""
    return {"messages": [model.invoke(state['messages'])]}

def should_continue(state: AgentState) -> str:
    """Routing function verifying tool calls."""
    last_msg = state['messages'][-1]
    if last_msg.tool_calls:
        return "tools"
    return END

# Instantiate Graph builder
workflow = StateGraph(AgentState)

# Add processing nodes
workflow.add_node("agent", call_agent)
workflow.add_node("tools", tool_node)

# Set execution boundaries and routing checks
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
workflow.add_edge("tools", "agent")

app = workflow.compile()
```

---

## 🤖 Appendix: Classical AI Search & Reinforcement Learning

### 1. A* Pathfinding Search
A* evaluates nodes using $f(n) = g(n) + h(n)$ where $g(n)$ is actual path cost and $h(n)$ is heuristic distance estimation to the target.

```python
import heapq

def a_star_search(graph, start, goal, heuristics):
    pq = [] # Priority queue containing tuples of (f_score, cost, node, path)
    heapq.heappush(pq, (0 + heuristics[start], 0, start, [start]))
    visited = set()

    while pq:
        f, g, current, path = heapq.heappop(pq)
        if current == goal:
            return path, g
        if current in visited:
            continue
        visited.add(current)

        for neighbor, weight in graph[current].items():
            if neighbor not in visited:
                g_new = g + weight
                f_new = g_new + heuristics[neighbor]
                heapq.heappush(pq, (f_new, g_new, neighbor, path + [neighbor]))
    return None, float('inf')
```

---

### 2. Deep Q-Networks (DQN)
DQN scales standard Reinforcement Learning Q-learning actions to continuous dimensional spaces using Neural Networks to approximate $Q(s, a)$.

```python
import torch.nn as nn

class DeepQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim) # Predicts action Q-values
        )

    def forward(self, state):
        return self.net(state)
```
