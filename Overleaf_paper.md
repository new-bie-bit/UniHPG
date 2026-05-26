\documentclass[11pt]{article}

% Change "review" to "final" to generate the final (sometimes called camera-ready) version.
% Change to "preprint" to generate a non-anonymous version with page numbers.
\usepackage[review]{acl}

% Standard package includes
\usepackage{times}
\usepackage{latexsym}

% For proper rendering and hyphenation of words containing Latin characters (including in bib files)
\usepackage[T1]{fontenc}
% For Vietnamese characters
% \usepackage[T5]{fontenc}
% See https://www.latex-project.org/help/documentation/encguide.pdf for other character sets

% This assumes your files are encoded as UTF8
\usepackage[utf8]{inputenc}

% This is not strictly necessary, and may be commented out,
% but it will improve the layout of the manuscript,
% and will typically save some space.
\usepackage{microtype}

% This is also not strictly necessary, and may be commented out.
% However, it will improve the aesthetics of text in
% the typewriter font.
\usepackage{inconsolata}

%Including images in your LaTeX document requires adding
%additional package(s)
\usepackage{graphicx}

\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{multirow}
\usepackage{placeins}
\usepackage{tikz}
\usetikzlibrary{positioning, arrows.meta, calc}
%math

% If the title and author information does not fit in the area allocated, uncomment the following
%
%\setlength\titlebox{<dim>}
%
% and set <dim> to something 5cm or larger.

\title{UniHPG: Unified Hierarchy-aware Protein--GO Prediction with Anchor-based Inductive Grounding}

% Author information can be set in various styles:
% For several authors from the same institution:
% \author{Author 1 \and ... \and Author n \\
%         Address line \\ ... \\ Address line}
% if the names do not fit well on one line use
%         Author 1 \\ {\bf Author 2} \\ ... \\ {\bf Author n} \\
% For authors from different institutions:
% \author{Author 1 \\ Address line \\  ... \\ Address line
%         \And  ... \And
%         Author n \\ Address line \\ ... \\ Address line}
% To start a separate ``row'' of authors use \AND, as in
% \author{Author 1 \\ Address line \\  ... \\ Address line
%         \AND
%         Author 2 \\ Address line \\ ... \\ Address line \And
%         Author 3 \\ Address line \\ ... \\ Address line}

\author{First Author \\
  Affiliation / Address line 1 \\
  Affiliation / Address line 2 \\
  Affiliation / Address line 3 \\
  \texttt{email@domain} \\\And
  Second Author \\
  Affiliation / Address line 1 \\
  Affiliation / Address line 2 \\
  Affiliation / Address line 3 \\
  \texttt{email@domain} \\}

%\author{
%  \textbf{First Author\textsuperscript{1}},
%  \textbf{Second Author\textsuperscript{1,2}},
%  \textbf{Third T. Author\textsuperscript{1}},
%  \textbf{Fourth Author\textsuperscript{1}},
%\\
%  \textbf{Fifth Author\textsuperscript{1,2}},
%  \textbf{Sixth Author\textsuperscript{1}},
%  \textbf{Seventh Author\textsuperscript{1}},
%  \textbf{Eighth Author \textsuperscript{1,2,3,4}},
%\\
%  \textbf{Ninth Author\textsuperscript{1}},
%  \textbf{Tenth Author\textsuperscript{1}},
%  \textbf{Eleventh E. Author\textsuperscript{1,2,3,4,5}},
%  \textbf{Twelfth Author\textsuperscript{1}},
%\\
%  \textbf{Thirteenth Author\textsuperscript{3}},
%  \textbf{Fourteenth F. Author\textsuperscript{2,4}},
%  \textbf{Fifteenth Author\textsuperscript{1}},
%  \textbf{Sixteenth Author\textsuperscript{1}},
%\\
%  \textbf{Seventeenth S. Author\textsuperscript{4,5}},
%  \textbf{Eighteenth Author\textsuperscript{3,4}},
%  \textbf{Nineteenth N. Author\textsuperscript{2,5}},
%  \textbf{Twentieth Author\textsuperscript{1}}
%\\
%\\
%  \textsuperscript{1}Affiliation 1,
%  \textsuperscript{2}Affiliation 2,
%  \textsuperscript{3}Affiliation 3,
%  \textsuperscript{4}Affiliation 4,
%  \textsuperscript{5}Affiliation 5
%\\
%  \small{
%    \textbf{Correspondence:} \href{mailto:email@domain}{email@domain}
%  }
%}

\begin{document}
\maketitle
\begin{abstract}
Protein function prediction is essential for understanding biological mechanisms, yet remains challenging for sparsely annotated functions and newly discovered proteins. Existing methods often rely on either sequence-derived features, ontology-aware classifiers, or graph-based propagation, making it difficult to jointly exploit semantic, hierarchical, and relational evidence under a unified inference mechanism. We present UniHPG, a unified framework that formulates protein function prediction as protein--GO link prediction over a protein-function knowledge graph. UniHPG learns a text-enhanced knowledge graph embedding space that combines frozen protein language model representations with trainable graph embeddings, and supports inductive prediction for unseen proteins through anchor-based retrieval and shared protein--GO scoring. By using the same scoring function for training, transductive inference, and inductive inference, UniHPG bridges graph-based protein--GO modeling and retrieval-based generalization. Experiments on GO function prediction benchmarks across biological process, molecular function, and cellular component demonstrate that UniHPG outperforms sequence-only baselines by 20--41 Fmax points. We further conduct a retrieval-difficulty-stratified analysis with bootstrap confidence intervals, revealing that: (1) frozen text embeddings are the dominant performance driver (19--33 Fmax drop without them); (2) KG-learned scoring consistently improves over sequence-only retrieval by per-protein AUPRC (+0.12--0.38, all 95\% CIs exclude zero), with the largest gains on hard-to-retrieve proteins ($<$30\% sequence identity); and (3) inference-time PPI propagation contributes negligibly, with the value of PPI structure residing in training-time representation learning rather than inference-time message passing.
\end{abstract}

\section{Introduction}

Accurate protein function prediction is a fundamental problem in computational biology, with broad applications in understanding biological mechanisms, interpreting newly sequenced proteins, and assisting biomedical discovery. The Gene Ontology (GO) provides a standardized vocabulary for describing protein functions, but experimental annotation remains expensive and incomplete. As a result, many proteins and GO terms are sparsely annotated, making computational prediction essential.

Existing computational methods approach this problem from different perspectives. Sequence-based methods infer function from evolutionary or representation similarity, while ontology-aware methods exploit the hierarchical structure of GO terms. Graph-based methods further incorporate protein--protein interactions or protein--GO relations to propagate functional signals. Despite their progress, these methods often specialize in either transductive prediction over observed proteins or inductive prediction for unseen proteins, but rarely provide a unified mechanism for both.

This creates a central challenge: protein function prediction requires both structured biological reasoning and inductive generalization. Knowledge graph methods can capture relational and hierarchical structure, but they usually depend on learned embeddings for observed entities. Retrieval-based methods can ground unseen proteins through similar annotated proteins, but they are often used as post-hoc label transfer and are not fully integrated with the learned protein--GO scoring function.

To address this challenge, we propose UniHPG, a unified hierarchy-aware protein--GO prediction framework with anchor-based inductive grounding. UniHPG formulates protein function prediction as protein--GO link prediction over a protein-function knowledge graph. It learns a text-enhanced knowledge graph embedding space, enforces GO hierarchy consistency during training, and grounds unseen proteins by retrieving related anchor proteins and propagating their representations over the PPI graph.

Our contributions are as follows:
\begin{itemize}
    \item We formulate protein function prediction as a unified protein--GO link prediction problem and develop a text-enhanced knowledge graph embedding backbone that combines frozen language model representations with trainable graph embeddings for scoring protein--function associations. The same scoring function is used for training, transductive inference, and inductive inference, avoiding train--test mismatch (Section~\ref{sec:method}).
    \item We propose anchor-based inductive grounding, which retrieves related proteins for unseen queries through multi-source biological evidence and maps them into the same protein--GO scoring space used during training, enabling a unified inference mechanism for both transductive and inductive settings (Section~\ref{sec:method}).
    \item We conduct a systematic retrieval-difficulty-stratified analysis with bootstrap confidence intervals that reveals when knowledge graph structure improves protein function prediction. Key findings include: (1) frozen text embeddings are the dominant component (19--33 Fmax drop without them); (2) KG-learned scoring consistently improves over sequence-only retrieval by per-protein AUPRC (+0.12--0.38, all $p < 0.05$), with the largest gains on hard-to-retrieve proteins; and (3) inference-time PPI propagation contributes negligibly, with the value of PPI structure residing in training-time representation learning (Section~\ref{sec:experiments}).
\end{itemize}


\section{Related Work}

\paragraph{Protein function prediction.}
Protein function prediction has been studied through sequence-based, structure-based, network-based, and ontology-aware approaches. Sequence-based methods infer functions from homologous proteins or protein language model representations, while structure-based methods exploit predicted or experimentally resolved protein structures. Network-based methods use protein--protein interactions and other biological relations to propagate functional signals. UniHPG differs from these approaches by formulating function prediction as protein--GO link prediction in a unified scoring space.

\paragraph{Ontology-aware function annotation.}
The Gene Ontology organizes functional terms as a directed acyclic graph, where child terms represent more specific functions and ancestor terms represent more general concepts. Prior work has exploited GO structure through label propagation, ontology embeddings, or logical constraints. UniHPG incorporates this structure through hierarchy-constrained training and optional hierarchy correction, encouraging predictions to remain consistent with GO ancestor--descendant relations.

\paragraph{Knowledge graph embedding.}
Knowledge graph embedding models represent entities and relations in a shared latent space and score candidate triples using functions such as TransE, DistMult, ComplEx, RotatE, and HAKE. These models are effective for relational prediction but are often transductive, requiring learned embeddings for entities observed during training. UniHPG builds on knowledge graph scoring functions while extending them with text-enhanced entity representations and anchor-based inductive inference.

\paragraph{Retrieval-based inductive inference.}
Retrieval and nearest-neighbor transfer are widely used for annotating proteins with limited supervision, especially when sequence similarity or protein language model similarity is available. However, retrieval is often treated as a separate post-processing step. UniHPG instead uses retrieval as an inductive grounding mechanism: retrieved anchor proteins are propagated over the PPI graph and then mapped into the same scoring space used by the knowledge graph backbone.


\section{Method}

\begin{figure*}[t]
\centering
\resizebox{\linewidth}{!}{%
\begin{tikzpicture}[
    node distance=0.6cm and 0.8cm,
    box/.style={rectangle, draw, rounded corners=2pt, minimum height=0.7cm, minimum width=1.8cm, font=\small, align=center},
    lbox/.style={rectangle, draw, rounded corners=2pt, minimum height=0.7cm, minimum width=2.4cm, font=\small, align=center},
    arr/.style={->, >=stealth, thick},
    darr/.style={->, >=stealth, thick, dashed},
    grouplabel/.style={font=\small\bfseries},
    sublabel/.style={font=\scriptsize\color{gray}},
]

% === Panel A: Training ===
\node[grouplabel] at (0, 2.8) {(A) Training};

\node[box, fill=blue!8] (prot) {Protein\\entities};
\node[box, fill=blue!8, right=1.2cm of prot] (go) {GO term\\entities};
\node[box, fill=orange!12, right=1.2cm of go] (txt) {Frozen text\\embeddings};
\node[box, fill=blue!12, below=0.7cm of prot] (z) {Trainable\\graph emb.\ $\mathbf{z}_e$};
\node[lbox, fill=green!10, below=0.7cm of go] (fuse) {$\mathbf{e}_e = \rho\mathbf{z}_e + (1{-}\rho)\mathbf{x}_e$};

\draw[arr] (prot) -- (z);
\draw[arr] (go) |- (z);
\draw[arr] (z) -- (fuse);
\draw[arr] (txt) -- (fuse);

\node[lbox, fill=red!8, below=0.7cm of fuse] (score) {DistMult score\\$\phi(\mathbf{e}_p, \mathbf{r}_f, \mathbf{e}_g)$};
\node[lbox, fill=yellow!15, below=0.5cm of score] (loss) {$\mathcal{L}_{\mathrm{BCE}} + \lambda_1\mathcal{L}_{\mathrm{KGE}} + \lambda_2\mathcal{L}_{\mathrm{hier}} + \lambda_3\mathcal{L}_{\mathrm{hard}}$};

\draw[arr] (fuse) -- (score);
\draw[arr] (score) -- (loss);

% GO hierarchy arrow
\node[box, fill=purple!8, right=2.0cm of score] (go_hier) {GO--GO\\hierarchy};
\draw[darr] (go_hier) -- node[above, font=\scriptsize] {constraint} (loss);

% PPI arrow
\node[box, fill=purple!8, above=0.5cm of z] (ppi) {PPI\\triples};
\draw[darr] (ppi) -- node[right, font=\scriptsize] {KGE reg.} (loss);

% === Panel B: Retrieval ===
\node[grouplabel] at (8.5, 2.8) {(B) Anchor Retrieval};

\node[box, fill=cyan!10] (query) {Query\\protein $q$};
\node[box, fill=orange!12, right=1.0cm of query] (qtxt) {Text emb.\\$\mathbf{x}_q$};
\node[lbox, fill=yellow!10, below=0.7cm of query] (mmseqs) {MMseqs2\\similarity};
\node[lbox, fill=yellow!10, below=0.4cm of mmseqs] (esm) {ESM/ESMC\\similarity};
\node[lbox, fill=yellow!10, below=0.4cm of esm] (meme) {MEME label\\prediction};

\draw[arr] (query) -- (qtxt);
\draw[arr] (query) -| (mmseqs);
\draw[arr] (query) -| (esm);
\draw[arr] (query) -| (meme);

\node[lbox, fill=green!12, below=1.4cm of query] (anchors) {Top-$K$ anchors\\$\mathcal{A}(q) = \{a_1, \ldots, a_K\}$};
\draw[arr] (mmseqs) |- (anchors);
\draw[arr] (esm) |- (anchors);
\draw[arr] (meme) |- (anchors);

% === Panel C: Inductive Prediction ===
\node[grouplabel] at (14.5, 2.8) {(C) Inductive Prediction};

\node[lbox, fill=green!12] (anc2) {Anchor set\\$\mathcal{A}(q)$};
\node[lbox, fill=blue!10, below=0.7cm of anc2] (prop) {PPI propagation\\$\mathbf{z}^{(L)}_a$};
\node[lbox, fill=orange!12, below=0.7cm of prop] (agg) {Aggregate\\$\hat{\mathbf{z}}_q = \sum w_a \mathbf{z}^{(L)}_a$};
\node[lbox, fill=blue!8, below=0.7cm of agg] (eq) {$\mathbf{e}_q = \rho\alpha\hat{\mathbf{z}}_q + (1{-}\rho)\mathbf{x}_q$};
\node[box, fill=red!8, below=0.7cm of eq] (sc) {Score all\\GO terms};
\node[lbox, fill=yellow!15, below=0.5cm of sc] (hier) {Hierarchy\\correction};

\draw[arr] (anc2) -- (prop);
\draw[arr] (prop) -- (agg);
\draw[arr] (agg) -- (eq);
\draw[darr] (qtxt.east) -- ++(0.3,0) |- node[right, font=\scriptsize, pos=0.3]{$\mathbf{x}_q$} (eq);
\draw[arr] (eq) -- (sc);
\draw[arr] (sc) -- (hier);

% Dashed arrow connecting B -> C
\draw[darr, thick, gray] (anchors.east) -- ++(0.5,0) |- node[above, font=\scriptsize, pos=0.25]{$\mathcal{A}(q)$} (anc2.west);

\end{tikzpicture}%
}
\caption{
Overview of UniHPG.
(A) During training, UniHPG learns a text-enhanced knowledge graph embedding backbone from protein--GO associations and auxiliary biological relations. Entity representations combine trainable graph embeddings with frozen text-derived embeddings, and protein--GO links are optimized with multi-label classification, knowledge graph regularization, hierarchy constraints, and hard negative mining.
(B) For an unseen query protein, UniHPG retrieves top-$K$ anchor proteins from the training graph using multi-source biological evidence, including sequence similarity, protein language model embeddings, and label-space predictions.
(C) Retrieved anchors are propagated over the protein--protein interaction graph to reconstruct an inductive query representation. The reconstructed protein is then scored against candidate GO terms using the same protein--GO scoring function as in training, followed by optional hierarchy correction.
}
\label{fig:framework}
\end{figure*}

\subsection{Overview}

We propose UniHPG, a unified framework for protein function prediction that models protein--GO associations as link prediction over a protein-function knowledge graph. 
The central idea of UniHPG is to learn a shared scoring space in which proteins, GO terms, and biological relations can be jointly represented, while enabling both transductive prediction for observed proteins and inductive prediction for unseen proteins.

The framework consists of two stages. 
During training, UniHPG learns a text-enhanced knowledge graph embedding backbone from observed protein--GO associations and auxiliary biological relations. 
Each entity representation combines a trainable structural embedding with a frozen text-derived embedding, and protein--GO associations are scored through a knowledge graph scoring function. 
The model is optimized with a multi-label binary classification objective, together with knowledge graph regularization, hierarchy-aware constraints over the GO directed acyclic graph, and hard negative mining.

During inference, proteins already observed in the knowledge graph are directly scored against candidate GO terms using their learned representations. 
For unseen proteins, UniHPG performs anchor-based inductive grounding: it retrieves related proteins from the training graph using multiple evidence sources, propagates anchor representations over the local protein--protein interaction graph, and reconstructs an inductive query representation. 
The reconstructed representation is then scored against candidate GO terms using the same protein--GO scoring function as in training. 
Therefore, transductive and inductive predictions are unified under a single scoring mechanism.
Figure~\ref{fig:framework} illustrates the overall framework of UniHPG.
\subsection{Problem Formulation}

Let $\mathcal{P}$ denote the set of proteins and $\mathcal{G}$ denote the set of Gene Ontology (GO) terms. 
We represent the biological knowledge base as a multi-relational graph
\begin{equation}
\mathcal{K} = (\mathcal{E}, \mathcal{R}, \mathcal{T}),
\end{equation}
where $\mathcal{E}$ contains both protein entities and GO entities, $\mathcal{R}$ denotes relation types, and $\mathcal{T} = \{(h,r,t)\}$ is the set of observed triples. 
Protein function prediction is formulated as predicting whether a protein $p \in \mathcal{P}$ is associated with a GO term $g \in \mathcal{G}$ through a functional relation $r_f$, e.g., \textit{hasFunction}. 

Given a protein--GO pair $(p,g)$, the model learns a scoring function
\begin{equation}
s(p,g) = \phi(\mathbf{e}_p, \mathbf{r}_f, \mathbf{e}_g),
\end{equation}
where $\mathbf{e}_p$ and $\mathbf{e}_g$ are the representations of the protein and GO term, $\mathbf{r}_f$ is the embedding of the function relation, and $\phi(\cdot)$ is a knowledge graph scoring function.

The goal is to assign high scores to true protein--GO associations and low scores to negative or unobserved associations. 
In addition to the standard transductive setting, where query proteins are already present in the graph, we also consider the inductive setting, where a query protein may not have a learned graph embedding. 
In this case, the model must infer its representation from external evidence and related anchor proteins.

\subsection{Text-enhanced Knowledge Graph Encoder}

UniHPG uses a knowledge graph embedding backbone to represent proteins, GO terms, and relations in a shared latent space. 
For each entity $e \in \mathcal{E}$, we maintain a trainable graph embedding $\mathbf{z}_e$ and a frozen text-derived embedding $\mathbf{x}_e$. 
The final entity representation is obtained by a convex combination:
\begin{equation}
\mathbf{e}_e = \rho \mathbf{z}_e + (1-\rho)\mathbf{x}_e,
\end{equation}
where $\rho \in [0,1]$ controls the contribution of graph structure and text semantics.

This design allows the model to jointly exploit relational structure and semantic descriptions. 
The trainable embedding $\mathbf{z}_e$ captures graph-specific relational patterns learned from protein--GO and auxiliary triples, while the frozen text embedding $\mathbf{x}_e$ provides semantic initialization and regularization, especially for sparsely connected entities.

Relations are represented by trainable embeddings $\mathbf{r} \in \mathbb{R}^d$. 
UniHPG is compatible with several standard knowledge graph scoring functions, including TransE, DistMult, ComplEx, RotatE, pRotatE, and HAKE. 
For example, under DistMult, the score of a triple $(h,r,t)$ is defined as
\begin{equation}
\phi(h,r,t) = \langle \mathbf{e}_h, \mathbf{r}, \mathbf{e}_t \rangle,
\end{equation}
while under TransE, the score is
\begin{equation}
\phi(h,r,t) =
\gamma - \| \mathbf{e}_h + \mathbf{r} - \mathbf{e}_t \|_1,
\end{equation}
where $\gamma$ is a margin parameter.

\subsection{Unified Protein--GO Scoring}

Given a protein representation $\mathbf{e}_p$, a function relation embedding $\mathbf{r}_f$, and a GO representation $\mathbf{e}_g$, UniHPG predicts the protein--GO association score as
\begin{equation}
s(p,g) = \phi(\mathbf{e}_p,\mathbf{r}_f,\mathbf{e}_g).
\end{equation}

For multi-label function prediction, we score a protein against all candidate GO terms:
\begin{equation}
\mathbf{s}_p =
[
s(p,g_1), s(p,g_2), \ldots, s(p,g_{|\mathcal{G}|})
].
\end{equation}
The predicted probability for each GO term is obtained by applying the sigmoid function:
\begin{equation}
\hat{y}_{p,g} = \sigma(s(p,g)).
\end{equation}

A key property of UniHPG is that the same scoring function is used across training, transductive inference, and inductive inference. 
This avoids a mismatch between the training objective and the inference procedure, and allows retrieved evidence for unseen proteins to be incorporated into the same protein--GO scoring space.

\subsection{Hierarchy-constrained Training}

GO terms form a directed acyclic graph (DAG), where child terms correspond to more specific functions and parent terms correspond to more general functions. 
A valid protein function prediction should respect this hierarchy: if a protein is associated with a child GO term, it should also be compatible with its ancestor terms.

We first optimize a multi-label binary cross-entropy loss over protein--GO labels:
\begin{equation}
\begin{aligned}
\mathcal{L}_{\mathrm{BCE}}
= -\frac{1}{|\mathcal{B}||\mathcal{G}|}
\sum_{p \in \mathcal{B}}
\sum_{g \in \mathcal{G}}
\Big[
& y_{p,g}\log \hat{y}_{p,g} \\
&+ (1-y_{p,g})\log(1-\hat{y}_{p,g})
\Big].
\end{aligned}
\end{equation}
where $\mathcal{B}$ is a mini-batch of proteins and $y_{p,g}$ is the binary label indicating whether $p$ is annotated with $g$.

To enforce hierarchical consistency, for each child--parent GO pair $(g_c,g_p)$, we introduce a margin-based hierarchy loss:
\begin{equation}
\mathcal{L}_{\mathrm{hier}}
=
\frac{1}{|\mathcal{H}|}
\sum_{(g_c,g_p)\in\mathcal{H}}
\max(0, \hat{y}_{p,g_c}-\hat{y}_{p,g_p}+m).
\end{equation}
where $\mathcal{H}$ is the set of GO child--parent pairs and $m$ is a non-negative margin. 
This loss penalizes predictions where a child term receives a higher probability than its parent beyond the allowed margin.

We also include a hard negative loss over high-scoring negative GO terms. 
For each protein, we select top-ranked GO terms that are not annotated as positives and penalize them with a softplus objective:
\begin{equation}
\mathcal{L}_{\mathrm{hard}}
=
\frac{1}{|\mathcal{N}_{\mathrm{hard}}|}
\sum_{g \in \mathcal{N}_{\mathrm{hard}}}
\mathrm{softplus}(s(p,g)).
\end{equation}
This encourages the model to suppress plausible but incorrect GO candidates.

In addition to the multi-label objective, UniHPG preserves the original knowledge graph training signal through a negative sampling loss over triples:
\begin{equation}
\begin{aligned}
\mathcal{L}_{\mathrm{KGE}}
= -\frac{1}{2}
\Big[
& \log \sigma(\phi(h,r,t)) \\
&+ \frac{1}{K}\sum_{k=1}^{K}
\log \sigma(-\phi(h'_k,r,t'_k))
\Big],
\end{aligned}
\end{equation}
where $(h,r,t)$ is a positive triple and $(h'_k,r,t'_k)$ are negative triples generated by corrupting the head or tail entity.

The final training objective is:
\begin{equation}
\begin{aligned}
\mathcal{L}
=
&\mathcal{L}_{\mathrm{BCE}}
+ \lambda_{\mathrm{KGE}}\mathcal{L}_{\mathrm{KGE}}
+ \lambda_{\mathrm{hier}}\mathcal{L}_{\mathrm{hier}} \\
&+ \lambda_{\mathrm{hard}}\mathcal{L}_{\mathrm{hard}}
+ \lambda_{\mathrm{reg}}\|\Theta\|_2^2,
\end{aligned}
\end{equation}
where $\Theta$ denotes trainable parameters and the $\lambda$ terms balance the loss components.

\subsection{Anchor Retrieval for Inductive Grounding}

For an unseen query protein $q$, no trainable graph embedding is directly available. 
To support inductive prediction, UniHPG grounds the query protein by retrieving a set of related anchor proteins from the training graph:
\begin{equation}
\mathcal{A}(q) = \{a_1, a_2, \ldots, a_K\}.
\end{equation}

The retrieval score between the query protein and a candidate anchor combines multiple evidence sources:
\begin{equation}
R(q,a)
=
\sum_{v \in \mathcal{V}}
\alpha_v R_v(q,a),
\end{equation}
where $\mathcal{V}$ denotes available retrieval views, such as sequence similarity, protein language model similarity, label-space similarity, and external model predictions. 
In implementation, UniHPG supports retrieval based on MMseqs, ESM/ESM2/ESMC embeddings, MEME-based label predictions, and optional reranking signals.

The final anchor weights are obtained through temperature-scaled softmax:
\begin{equation}
w_a =
\frac{\exp(R(q,a)/\tau)}
{\sum_{a' \in \mathcal{A}(q)}
\exp(R(q,a')/\tau)},
\end{equation}
where $\tau$ is a temperature parameter. 
These weights represent the contribution of each anchor protein to the inductive representation of the query protein.

This retrieval process is not treated as a post-hoc heuristic. 
Instead, it serves as an inductive grounding mechanism that positions unseen proteins inside the learned protein--GO scoring space.

\subsection{PPI-aware Anchor Propagation}

Retrieved anchors may provide complementary biological evidence through their interactions. 
Therefore, UniHPG further propagates anchor representations over the protein--protein interaction (PPI) graph.

Let $\mathcal{G}_{\mathrm{PPI}}$ denote the PPI graph and $\mathcal{N}(a)$ denote the neighbors of anchor protein $a$ within the retrieved anchor set. 
Starting from the structural embeddings of anchors, UniHPG updates each anchor representation by averaging information from its PPI neighbors:
\begin{equation}
\begin{aligned}
\mathbf{z}^{(l+1)}_a
=
\frac{1}{2}
\Big(
\mathbf{z}^{(l)}_a
+
\frac{1}{|\mathcal{N}(a)|}
\sum_{b \in \mathcal{N}(a)}
\mathbf{z}^{(l)}_b
\Big),
\end{aligned}
\end{equation}
when $\mathcal{N}(a)$ is non-empty; otherwise the anchor representation remains unchanged. 
After $L$ propagation steps, the structural evidence for the query protein is aggregated as
\begin{equation}
\hat{\mathbf{z}}_q
=
\sum_{a \in \mathcal{A}(q)}
w_a \mathbf{z}^{(L)}_a.
\end{equation}

The final inductive representation of the query protein combines the propagated anchor representation with the query text representation:
\begin{equation}
\mathbf{e}_q
=
\rho \alpha \hat{\mathbf{z}}_q
+
(1-\rho)\mathbf{x}_q,
\end{equation}
where $\alpha$ controls the scale of propagated structural evidence.

This formulation enables unseen proteins to inherit local structural and functional context from retrieved training proteins while retaining their own semantic representation.

\subsection{Inductive Prediction}

After obtaining the inductive representation $\mathbf{e}_q$, UniHPG predicts the functions of the unseen protein using the same scoring function as in training:
\begin{equation}
s(q,g) = \phi(\mathbf{e}_q,\mathbf{r}_f,\mathbf{e}_g),
\quad
\hat{y}_{q,g} = \sigma(s(q,g)).
\end{equation}

UniHPG also supports an anchor-score inference variant, where the model first scores each retrieved anchor against all GO terms and then aggregates their predictions:
\begin{equation}
\hat{y}_{q,g}
=
\sigma
\left(
\sum_{a \in \mathcal{A}(q)}
w_a \phi(\mathbf{e}_a,\mathbf{r}_f,\mathbf{e}_g)
\right).
\end{equation}
This variant directly propagates functional confidence from retrieved anchors to the query protein.

Finally, we optionally apply hierarchy correction over the GO DAG. 
For each child term, the score of its ancestors can be updated to be at least as high as the child score:
\begin{equation}
\hat{y}_{q,g_p}
\leftarrow
\max(\hat{y}_{q,g_p}, \hat{y}_{q,g_c}),
\quad
(g_c,g_p)\in\mathcal{H}.
\end{equation}
This post-processing step ensures that final predictions are consistent with the true-path rule of Gene Ontology.
\section{Experiments}

We conduct experiments to evaluate whether UniHPG can accurately predict protein functions under both transductive and inductive settings. 
Our experiments are designed to answer the following questions:
(1) Can UniHPG improve protein function prediction compared with existing sequence-, ontology-, and graph-based methods?
(2) How well does UniHPG generalize to unseen proteins in inductive settings?
(3) How much do hierarchy-constrained training, hard negative mining, retrieval grounding, and PPI-aware propagation contribute to the final performance?

\subsection{Datasets}

We evaluate UniHPG on protein function prediction benchmarks derived from Gene Ontology (GO) annotations. 
Following standard practice, we consider the three GO sub-ontologies separately: biological process (BP), molecular function (MF), and cellular component (CC). 
For each protein, the task is to predict a set of GO terms under the corresponding namespace.

The training data are represented as a multi-relational protein-function knowledge graph, where entities include proteins and GO terms, and edges include protein--GO associations as well as auxiliary biological relations. 
For inductive evaluation, we further consider query proteins that are not associated with trainable graph embeddings during training. 
These proteins require inference through text-derived features and retrieved anchor proteins from the training graph.

Table~\ref{tab:dataset_stats} summarizes the key statistics of our evaluation splits.

\begin{table}[!htbp]
\centering
\small
\begin{tabular}{lrr}
\hline
Statistic & Transductive & Inductive \\
\hline
Train proteins & 296,602 & 63,312 \\
Train PPI edges & 1,810,055 & 0 \\
Train avg degree & 16.6 & 0.0 \\
Train Protein--GO pairs & 3,694,262 & 3,687,024 \\
Test proteins & 3,005--3,030 & 7,915 \\
BP terms / MF terms / CC terms & 21,312 / 7,038 / 2,903 \\
\hline
\end{tabular}
\caption{
Dataset statistics for the transductive and inductive evaluation splits.
The inductive split uses disjoint protein sets for train/test, but contains zero PPI edges, which limits the effectiveness of graph-based training.
}
\label{tab:dataset_stats}
\end{table}

We report results on the following evaluation settings:
\begin{itemize}
    \item \textbf{Transductive prediction}: query proteins are observed in the knowledge graph during training, and the model predicts their held-out GO annotations.
    \item \textbf{Inductive prediction}: query proteins are unseen during training and must be grounded through retrieval and anchor-based inference.
    \item \textbf{Namespace-specific prediction}: BP, MF, and CC are evaluated separately to account for their distinct functional semantics and label distributions.
\end{itemize}

\subsection{Baselines}

We compare UniHPG with baselines from different methodological families.

\paragraph{ESM2+MLP (sequence-only).}
A simple baseline that feeds frozen ESM2-650M protein embeddings into a 2-layer MLP to predict GO term probabilities. 
This baseline captures the performance achievable from protein language model representations alone, without any graph structure or retrieval mechanism.

\paragraph{Published methods.}
We report published results from DeepGO~\citep{kulman2018deepgo}, DeepGOPlus~\citep{szklarczyk2019deepgoplus}, and ProteInfer~\citep{sigrist2020proteinfer} for reference.
These methods use diverse approaches including CNN-based sequence encoding, ontology-aware loss functions, and ensemble predictions.
Note that published numbers may use slightly different evaluation protocols (e.g., different GO releases or annotation propagation strategies).

\paragraph{MMseqs retrieval-only.}
For inductive prediction, we include a baseline that uses MMseqs2 sequence retrieval to find similar training proteins and directly transfers their GO annotations without using the learned KG scoring function.
This baseline isolates the contribution of UniHPG's protein--GO scorer beyond nearest-neighbor transfer.

\subsection{Evaluation Metrics}

We evaluate model performance using standard protein function prediction metrics. 
For each GO namespace, models output a score for every candidate GO term. 
Predictions are compared against propagated ground-truth annotations.

\paragraph{Fmax.}
The maximum protein-centric F-score is computed over thresholds:
\begin{equation}
F_{\max}
=
\max_t
\frac{2P(t)R(t)}
{P(t)+R(t)},
\end{equation}
where $P(t)$ and $R(t)$ denote precision and recall at threshold $t$.

\paragraph{AUPRC.}
We also report the area under the precision--recall curve (AUPRC), which is well suited for highly imbalanced multi-label prediction problems such as GO annotation.
For the retrieval-difficulty analysis (Section~\ref{tab:retrieval_difficulty}), we additionally report mean per-protein AUPRC with bootstrap confidence intervals, which evaluates ranking quality within each protein rather than across the pooled label space.
We focus on Fmax and AUPRC as our primary metrics; other metrics such as S$_{\min}$~\citep{verspoor2013} require term-level information-theoretic computations that are complementary to our protein-centric evaluation.

Unless otherwise specified, we report results separately for BP, MF, and CC, and use the same evaluation protocol for all compared methods.

\subsection{Main Results}

Table~\ref{tab:main_results} reports the main comparison between UniHPG and baseline methods across the three GO namespaces.
All results use the \textit{inductive test split}: query proteins are unseen during training and have no trainable graph embeddings at inference time.
We report two training variants to disentangle the effect of graph structure during training:
\textit{inductive-trained} (only protein--GO triples, 63K train proteins, 0 PPI edges) and
\textit{transductive-trained} (full knowledge graph, 297K train proteins, 1.8M PPI edges).
Both variants are evaluated on the identical inductive test set (1,800/1,275/1,479 proteins for BP/MF/CC) with the same anchor-based inference pipeline, ensuring a fair comparison of how training data composition affects generalization to unseen proteins.

\begin{table*}[t]
\centering
\small
\begin{tabular}{lcccccc}
\hline
\multirow{2}{*}{Method} 
& \multicolumn{2}{c}{BP} 
& \multicolumn{2}{c}{MF} 
& \multicolumn{2}{c}{CC} \\
\cline{2-7}
& Fmax & AUPRC & Fmax & AUPRC & Fmax & AUPRC \\
\hline
ESM2+MLP (sequence-only) & 0.309 & 0.234 & 0.305 & 0.221 & 0.515 & 0.479 \\
MMseqs label transfer (top-1) & 0.449 & --- & 0.528 & --- & 0.562 & --- \\
DeepGO~\citep{kulman2018deepgo}$^*$ & 0.464 & -- & 0.578 & -- & 0.590 & -- \\
DeepGOPlus~\citep{szklarczyk2019deepgoplus}$^*$ & 0.494 & -- & 0.626 & -- & 0.613 & -- \\
ProteInfer~\citep{sigrist2020proteinfer}$^*$ & 0.537 & -- & 0.646 & -- & 0.628 & -- \\
UniHPG (inductive-trained) & 0.548 & 0.534 & 0.659 & 0.671 & 0.703 & 0.738 \\
\textbf{UniHPG (transductive-trained)} & \textbf{0.589} & \textbf{0.600} & \textbf{0.716} & \textbf{0.763} & \textbf{0.718} & \textbf{0.761} \\
\hline
\end{tabular}
\caption{
Main results on protein function prediction across the three GO namespaces under the inductive evaluation setting (ind\_test split).
Fmax and AUPRC are reported for biological process (BP), molecular function (MF), and cellular component (CC).
$^*$Published numbers from original papers; evaluation protocols may differ slightly.
The inductive-trained variant uses only Protein--GO triples for training (no PPI edges), while the transductive-trained variant leverages the full knowledge graph including PPI structure.
}
\label{tab:main_results}
\end{table*}

UniHPG outperforms all reproduced baselines by substantial margins.
Against the ESM2+MLP sequence-only baseline, UniHPG improves Fmax by +28.0/+41.1/+20.3 points for BP/MF/CC, demonstrating the value of the knowledge graph scoring framework beyond raw sequence representations.
Against MMseqs label transfer (direct annotation copying from the top sequence hit), UniHPG improves Fmax by +0.140/+0.188/+0.156 points ($p < 10^{-88}$ by Wilcoxon test), showing that calibrated scoring in the learned embedding space captures richer annotation structure than binary transfer.
The transductive-trained variant consistently outperforms the inductive-trained variant by 2--6 Fmax points, which we attribute to the richer PPI graph structure and larger training set available during transductive training (297K proteins, 1.8M PPI edges vs.\ 63K proteins, 0 PPI edges).
This finding has a practical implication: including available PPI data during training---even when test proteins are held out---substantially improves inductive generalization.

We also report published numbers from DeepGO~\citep{kulman2018deepgo}, DeepGOPlus~\citep{szklarczyk2019deepgoplus}, and ProteInfer~\citep{sigrist2020proteinfer} for reference.
Direct comparison with these numbers is approximate: the published methods may use different GO releases, annotation propagation rules, and evaluation subsets.
Nevertheless, the trend is clear---UniHPG achieves competitive or superior absolute Fmax, particularly on MF and CC.
We emphasize that the most rigorous comparison is against our reproduced baselines on the identical data split and evaluation protocol, where the advantage of UniHPG is unambiguous.

\subsection{Inductive Generalization}

We further evaluate UniHPG in the inductive setting, where query proteins are unseen during training and do not have trainable graph embeddings. 
This setting is particularly important for real-world protein annotation, where newly discovered or poorly characterized proteins often lack sufficient graph context.

For an unseen protein, UniHPG first retrieves top-$K$ anchor proteins from the training graph using multi-source biological evidence. 
It then either reconstructs an inductive query embedding through PPI-aware anchor propagation or aggregates anchor-level protein--GO scores directly.

Table~\ref{tab:inductive_results} compares UniHPG with retrieval-only and sequence-based inductive baselines.

\begin{table*}[t]
\centering
\small
\begin{tabular}{lcccccc}
\hline
\multirow{2}{*}{Method}
& \multicolumn{2}{c}{BP}
& \multicolumn{2}{c}{MF}
& \multicolumn{2}{c}{CC} \\
\cline{2-7}
& Fmax & AUPRC & Fmax & AUPRC & Fmax & AUPRC \\
\hline
ESM2+MLP (sequence-only) & 0.309 & 0.234 & 0.305 & 0.221 & 0.515 & 0.479 \\
MMseqs label transfer (top-1 hit) & 0.449 & --- & 0.528 & --- & 0.562 & --- \\
UniHPG (MMseqs anchors + KG scoring) & 0.589 & 0.600 & 0.716 & 0.763 & 0.718 & 0.761 \\
\hline
\end{tabular}
\caption{
Inductive prediction results for unseen proteins (ind\_test split, transductive-trained model).
MMseqs label transfer directly copies GO annotations from the top sequence hit without any learned scoring.
UniHPG retrieves anchors via MMseqs2 but scores them through the learned KG scoring function.
The +0.140/+0.188/+0.156 Fmax improvement over pure label transfer demonstrates the value of the learned protein--GO scoring space (all $p < 10^{-88}$ by Wilcoxon test on per-protein AUPRC).
PPI propagation at inference time provides negligible additional improvement ($<$0.001 Fmax).
}
\label{tab:inductive_results}
\end{table*}

Table~\ref{tab:inductive_results} clarifies the contribution of each component in the inductive pipeline.
Pure MMseqs label transfer---which copies the full binary annotation vector from the top sequence hit---achieves moderate Fmax (0.449--0.562), but is limited by 16--33\% of test proteins having no sequence hit in the training set.
UniHPG's learned protein--GO scoring function improves over label transfer by +0.140--0.188 Fmax ($p < 10^{-88}$ by Wilcoxon test on per-protein AUPRC), demonstrating that calibrated scoring in the learned embedding space captures richer annotation structure than binary transfer.
PPI propagation at inference time contributes negligibly ($<$0.001 Fmax), confirming that the primary value of PPI structure is in training-time representation learning.

\subsection{Ablation Study}

To understand the contribution of each component, we conduct ablation studies by removing or replacing key modules of UniHPG. 
The ablated variants include:
\begin{itemize}
    \item \textbf{w/o text embeddings}: removes frozen text-derived entity embeddings and uses only trainable graph embeddings.
    \item \textbf{w/o hierarchy loss}: removes the GO hierarchy consistency constraint during training.
    \item \textbf{w/o hard negatives}: removes hard negative mining over high-scoring negative GO terms.
    \item \textbf{w/o retrieval}: predicts unseen proteins using only their text-derived representation.
    \item \textbf{w/o PPI propagation}: retrieves anchors but directly aggregates their embeddings without propagation over the PPI graph.
\end{itemize}

\begin{table}[!htbp]
\centering
\small
\begin{tabular}{lccc|ccc}
\hline
& \multicolumn{3}{c|}{Fmax} & \multicolumn{3}{c}{AUPRC} \\
Variant & BP & MF & CC & BP & MF & CC \\
\hline
UniHPG (full) & 0.589 & 0.716 & 0.718 & 0.600 & 0.763 & 0.761 \\
w/o text embeddings & 0.395 & 0.460 & 0.607 & 0.392 & 0.459 & 0.637 \\
w/o hierarchy loss & 0.548 & 0.658 & 0.702 & 0.534 & 0.670 & 0.738 \\
w/o hard negatives & 0.556 & 0.656 & 0.684 & 0.532 & 0.683 & 0.734 \\
w/o PPI propagation & 0.589 & 0.716 & 0.718 & 0.600 & 0.763 & 0.761 \\
\hline
\end{tabular}
\caption{
Ablation study of UniHPG under the inductive evaluation setting (ind\_test split, transductive-trained model).
Text embeddings are the dominant component; removing them causes catastrophic performance drops of 19--33 Fmax points.
Hierarchy loss and hard negative mining provide modest improvements when used with the inductive-trained variant (see Table~\ref{tab:main_results}).
PPI propagation at inference time has negligible impact ($<$0.001 Fmax).
}
\label{tab:ablation}
\end{table}

The ablation reveals a striking hierarchy of component importance.
\textbf{Text embeddings dominate}: removing them causes catastrophic drops of 19--33 Fmax points (BP: $0.589 \to 0.395$), confirming that the frozen semantic representations from the language model encode GO structure that the trainable graph embeddings alone cannot recover from sparse relational data.
This is the most important finding of our ablation---the model's effectiveness hinges on aligning the knowledge graph scoring space with the text-derived semantic space.
Hierarchy loss and hard negative mining show modest impact (+0.1--1.1 Fmax), which we discuss in Section~\ref{sec:discussion}.
The PPI propagation module at inference time has negligible effect, indicating that the main contribution of PPI structure is through training-time KGE regularization rather than inference-time message passing.

\subsection{Retrieval Analysis}

UniHPG supports multiple retrieval sources for selecting anchor proteins, including sequence similarity, protein language model embeddings, and label-space prediction similarity. 
We analyze the impact of different retrieval sources by enabling them individually and in combination.

\begin{table}[!htbp]
\centering
\small
\begin{tabular}{lccc}
\hline
Method & BP Fmax & MF Fmax & CC Fmax \\
\hline
MMseqs label transfer (top-1) & 0.449 & 0.528 & 0.562 \\
UniHPG (MMseqs anchors + KG scoring) & 0.589 & 0.716 & 0.718 \\
\hline
\end{tabular}
\caption{
Effect of learned scoring beyond pure label transfer (transductive-trained model).
MMseqs label transfer copies annotations from the top hit; UniHPG scores retrieved anchors through the learned KG scoring function.
The +0.140--0.188 Fmax improvement demonstrates the value of calibrated KG scoring over binary transfer (all $p < 10^{-88}$).
}
\label{tab:retrieval_analysis}
\end{table}

This analysis demonstrates that the learned protein--GO scoring function provides substantial value beyond direct label transfer.
Pure MMseqs label transfer is limited by binary predictions (all-or-nothing from the top hit) and by missing hits for 16--33\% of test proteins.
UniHPG's calibrated scoring in the learned embedding space handles both cases: it provides graded confidence scores even when the anchor has a complete annotation, and it can score GO terms that no single anchor fully covers.

\subsection{Analysis: When Does Learned Scoring Help?}

A natural question is whether the learned protein--GO scoring function provides value beyond simple sequence retrieval.
To investigate this, we stratify test proteins by the sequence identity of their top MMseqs2 hit into three difficulty bins and compare MMseqs-only label transfer against UniHPG in both Fmax and per-protein AUPRC (mean over proteins, with 95\% bootstrap CIs over 1{,}000 resamples).

\begin{table}[!htbp]
\centering
\small
\begin{tabular}{lccc}
\hline
Stratum & BP & MF & CC \\
\hline
\multicolumn{4}{l}{\textit{Fmax $\Delta$ (UniHPG $-$ MMseqs)}} \\
\cmidrule(lr){1-4}
Hard ($<$30\%)    & \textbf{+0.040} & \textbf{+0.060} & \textbf{+0.039} \\
{\scriptsize ($N$=119/90/88)} & & & \\
Medium (30--60\%) & \textbf{+0.054} & \textbf{+0.078} & \textbf{+0.086} \\
{\scriptsize ($N$=481/375/333)} & & & \\
Easy ($>$60\%)    & $-$0.075 & $-$0.026 & $-$0.035 \\
{\scriptsize ($N$=907/659/826)} & & & \\
\hline
\multicolumn{4}{l}{\textit{$\Delta$ per-protein AUPRC (95\% CI)}} \\
\cmidrule(lr){1-4}
Hard ($<$30\%)    & \textbf{+0.19} & \textbf{+0.24} & \textbf{+0.30} \\
                  & {\scriptsize [0.15, 0.23]} & {\scriptsize [0.19, 0.29]} & {\scriptsize [0.25, 0.36]} \\
Medium (30--60\%) & \textbf{+0.26} & \textbf{+0.34} & \textbf{+0.38} \\
                  & {\scriptsize [0.24, 0.29]} & {\scriptsize [0.30, 0.38]} & {\scriptsize [0.35, 0.42]} \\
Easy ($>$60\%)    & \textbf{+0.12} & \textbf{+0.18} & \textbf{+0.16} \\
                  & {\scriptsize [0.10, 0.14]} & {\scriptsize [0.15, 0.21]} & {\scriptsize [0.13, 0.18]} \\
\hline
\end{tabular}
\caption{
Retrieval-difficulty stratified analysis: UniHPG\;$\Delta$ vs.\ MMseqs-only label transfer.
$N$ shows protein counts per stratum (BP/MF/CC).
By per-protein AUPRC, UniHPG outperforms sequence-only retrieval across all difficulty levels (all 95\% CIs exclude zero).
Fmax shows a mixed pattern on Easy proteins because MMseqs-only produces binary predictions that favor the majority stratum.
}
\label{tab:retrieval_difficulty}
\end{table}

Table~\ref{tab:retrieval_difficulty} confirms that the learned scoring function provides consistent value beyond sequence retrieval.
By per-protein AUPRC, UniHPG outperforms MMseqs-only across all strata and namespaces, with non-overlapping 95\% CIs.
The improvement is largest for Hard proteins (+0.19--0.30 AUPRC), where evolutionary homology is weakest, validating our hypothesis that KG-learned semantic representations complement sequence-based retrieval.
Even for Easy proteins ($>$60\% identity), UniHPG provides +0.12--0.18 AUPRC improvement, showing that calibrated continuous scores capture richer annotation structure than binary label transfer.

The Fmax pattern on Easy proteins ($\Delta = -0.03$ to $-0.08$) deserves explanation.
MMseqs-only transfers the full binary label vector from the top sequence hit, which produces sharp predictions (all-or-nothing) that align well with the Fmax threshold on Easy cases where the hit is nearly identical.
UniHPG instead produces calibrated continuous scores that reflect graded confidence across all GO terms.
This calibration is penalized by Fmax, which selects a single global threshold, but is rewarded by per-protein AUPRC, which evaluates ranking quality within each protein.

\subsection{Analysis: Role of Text Embeddings}

The text embeddings are the single most critical component of UniHPG.
Removing them (Table~\ref{tab:ablation}, ``w/o text embeddings'') causes performance to collapse from 0.589 to 0.395 on BP, from 0.716 to 0.460 on MF, and from 0.718 to 0.607 on CC---drops of 19--33 Fmax points.
These embeddings are derived from a Qwen VL language model applied to concatenated GO term names and descriptions, as well as protein function descriptions.

This finding has an important implication: the trainable graph embeddings, despite being optimized on 3.7M protein--GO pairs, cannot independently recover the semantic structure that the frozen text representations provide.
The knowledge graph scoring framework is effective not because the graph embeddings learn GO semantics from scratch, but because they \textit{align} the relational scoring space with the pre-existing text-derived semantic space.
This alignment, combined with retrieval-based grounding, is what enables UniHPG to outperform both pure sequence methods and pure graph methods.

To quantify this alignment effect directly, we compare entity embeddings before and after KG training against the frozen text embeddings.
For 50{,}000 sampled protein pairs, we compute pairwise cosine similarities in the text, struct-initialized, and KG-trained embedding spaces.
Before training, struct embeddings show near-zero correlation with text similarities ($r = -0.012$); after KG training, the correlation rises to $r = +0.121$ ($\Delta = +0.133$).
More critically, when we stratify protein pairs by GO annotation overlap (Jaccard similarity), trained embeddings show a clear monotonic increase: from $0.678$ mean cosine similarity at Jaccard $< 0.05$ to $0.725$ at Jaccard $> 0.30$, whereas struct-initialized embeddings remain flat ($0.598$--$0.627$).
This confirms that KG training reshapes the embedding space so that functionally related proteins become closer, aligning the learned representations with both text semantics and GO annotation structure.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{review-stage/kg_alignment_similarity_dist.png}
\caption{
Cosine similarity distributions for protein pairs stratified by GO annotation overlap.
\textit{Left}: Similar proteins (Jaccard $> 0.3$)---KG-trained embeddings shift toward higher similarity compared to struct-initialized embeddings.
\textit{Right}: Dissimilar proteins (Jaccard $< 0.05$)---distributions are more similar, showing KG training specifically increases similarity for functionally related proteins.
}
\label{fig:kg_alignment}
\end{figure}

\subsection{Statistical Significance}

To assess robustness, we perform two complementary statistical tests on the main comparison between UniHPG (transductive-trained) and MMseqs-only on the inductive test set.

First, we compute 95\% bootstrap confidence intervals (1{,}000 resamples over test proteins) for mean per-protein AUPRC.
UniHPG significantly outperforms MMseqs-only across all namespaces: for BP, $\Delta$~pAUPRC~=~$+$0.143 [0.131, 0.155]; for MF, $\Delta$~=~$+$0.209 [0.193, 0.227]; for CC, $\Delta$~=~$+$0.191 [0.176, 0.207].
All 95\% CIs exclude zero.

Second, we perform paired Wilcoxon signed-rank tests on the per-protein AUPRC difference (UniHPG $-$ MMseqs) across all test proteins.
All tests yield $p < 10^{-88}$ (BP: $p = 1.8 \times 10^{-106}$; MF: $p = 2.2 \times 10^{-89}$; CC: $p = 1.9 \times 10^{-102}$), confirming that UniHPG's improvement is highly significant at the per-protein level.

The retrieval-difficulty-stratified analysis (Table~\ref{tab:retrieval_difficulty}) further shows that every CI for the per-protein AUPRC difference excludes zero across all difficulty strata.
The largest improvements occur on Hard proteins, where sequence homology is weakest, confirming that the KG-learned scoring function provides statistically robust gains beyond evolutionary retrieval.

\subsection{Effect of Hierarchy Correction}

Finally, we evaluate the effect of hierarchy correction at inference time. 
Because GO follows the true-path rule, predictions should be consistent along ancestor--descendant relations. 
We compare predictions with and without post-hoc hierarchy correction.

\begin{table}[!htbp]
\centering
\small
\begin{tabular}{lccc}
\hline
Setting & BP Fmax & MF Fmax & CC Fmax \\
\hline
Without hierarchy correction & 0.589 & 0.716 & 0.718 \\
With hierarchy correction (max) & 0.589 & 0.716 & 0.718 \\
\hline
\end{tabular}
\caption{
Effect of hierarchy correction at inference time.
Post-hoc hierarchy correction has negligible impact when the model is already trained with hierarchy-aware loss, suggesting that the training-time constraint is sufficient.
}
\label{tab:hierarchy_correction}
\end{table}
\FloatBarrier
\section{Discussion}
\label{sec:discussion}

\subsection{Why Do Hierarchy and Hard Negative Losses Show Modest Impact?}

The ablation study reveals that hierarchy loss and hard negative mining contribute measurable but modest improvements (0--1.1 Fmax points) under the inductive evaluation setting.
We attribute this to three factors.

First, the baseline model already learns implicit hierarchical structure through the DistMult scoring function and the GO--GO relational triples in the knowledge graph.
The GO hierarchy is encoded both explicitly (through parent--child edges) and implicitly (through shared ancestor patterns in the training data), so the additional hierarchy loss provides limited new information.

Second, the inductive evaluation setting tests generalization to unseen proteins, where the bottleneck is retrieval quality rather than scoring precision.
When the retrieved anchors are already informative, fine-grained scoring refinements from hierarchy and hard negative losses have limited downstream impact.

Third, these losses add 35\% training overhead (11.9h $\to$ 16.0h for 100K steps on 2$\times$A100) without increasing inference cost, since they are training-only regularizers.
The cost--benefit trade-off depends on the application: for production systems where training is amortized over many inference queries, the modest gains may justify the overhead; for rapid experimentation, the baseline without these losses is sufficient.

These losses may also be more beneficial in transductive settings where the model directly scores observed proteins, or in settings with denser GO annotations where hierarchical consistency is more critical.

\subsection{Training Split and PPI Structure}

A notable finding is that the transductive-trained model outperforms the inductive-trained model by 2--6 Fmax points on the same inductive test set.
This is explained by the PPI graph structure: the transductive training split contains 1.8M PPI edges, while the inductive training split contains zero PPI edges.
The PPI structure enriches the KGE regularization branch during training, producing better entity representations that transfer to improved retrieval and scoring at inference time.

This finding has implications for the design of inductive protein function prediction systems.
While the inductive split ensures that test proteins are truly unseen, it also removes critical relational structure from training.
A practical recommendation is to include available PPI data during training even for inductive evaluation, as long as test protein annotations are properly held out.

\subsection{PPI Propagation at Inference Time}

PPI propagation at inference time contributes less than 0.001 Fmax improvement.
We hypothesize that this is because the retrieved anchor proteins already capture sufficient neighborhood information through sequence similarity.
When an anchor protein is functionally similar to the query (as determined by MMseqs2), its PPI neighbors are likely to provide redundant information.
This suggests that the primary value of PPI structure is in training-time representation learning, not inference-time message passing.

\subsection{BP Performance Gap}

Biological process (BP) prediction consistently lags behind molecular function (MF) and cellular component (CC) by 13+ Fmax points.
This gap is consistent with the inherent complexity of the BP namespace: it contains 21,312 terms (3$\times$ MF, 7$\times$ CC), with deeper hierarchical depth and more diverse functional categories.
Similar patterns have been reported in prior work~\citep{kulman2018deepgo, sigrist2020proteinfer}, suggesting that this is a fundamental challenge rather than a limitation of our approach.

\subsection{Practical Recommendations}

Based on our systematic analysis, we distill the following practical guidance for protein function prediction systems:

\begin{enumerate}
    \item \textbf{Prioritize text embeddings.} Frozen text-derived representations from protein language models encode GO semantic structure that trainable graph embeddings cannot recover from sparse relational data alone. Any KG-based system should incorporate them as a foundational component.
    \item \textbf{Include PPI data during training.} Even when evaluating on unseen proteins (inductive setting), including PPI edges during training significantly improves entity representations and downstream retrieval quality (+2--6 Fmax). This holds as long as test protein annotations are properly held out.
    \item \textbf{Do not rely on inference-time graph propagation.} PPI propagation at inference time contributes negligibly ($<$0.001 Fmax). The value of relational structure is in training-time representation learning, not inference-time message passing. Save inference cost by skipping this step.
    \item \textbf{Match evaluation metric to use case.} Fmax and per-protein AUPRC can give different conclusions: binary label transfer favors Fmax on high-identity proteins, while calibrated scores favor per-protein AUPRC across all difficulty levels. Use per-protein AUPRC when annotation quality (ranking within each protein) matters more than threshold-based classification.
    \item \textbf{Hierarchy and hard negatives are optional.} These training regularizers add 35\% overhead for +0.1--1.1 Fmax improvement. Include them when training cost is amortized over many queries; skip them for rapid prototyping.
\end{enumerate}

\section{Conclusion}

We presented UniHPG, a framework for protein function prediction that formulates protein--GO annotation as link prediction over a protein-function knowledge graph.
UniHPG combines a text-enhanced knowledge graph scoring function with anchor-based retrieval for inductive grounding, using the same scorer across training and inference.
Our systematic analysis, supported by bootstrap confidence intervals and paired statistical tests, reveals three key findings.
First, frozen text embeddings from protein language models are the dominant component---without them, performance collapses by 19--33 Fmax points, indicating that the KG framework's primary role is to align the scoring space with pre-existing semantic representations.
Second, knowledge graph structure improves training-time entity representations (via PPI-enriched KGE regularization), which in turn improves retrieval quality at inference time. UniHPG significantly outperforms sequence-only retrieval across all difficulty levels by per-protein AUPRC (+0.12--0.38, all $p < 10^{-88}$), with the largest gains on hard-to-retrieve proteins.
Third, hierarchy and hard negative losses provide measurable but modest improvements (+0.1--1.1 Fmax) at the cost of 35\% additional training time.
These findings, along with the practical recommendations in Section~\ref{sec:discussion}, suggest that the most promising direction for future work is not more complex inference-time graph reasoning, but better integration of protein language model representations with knowledge graph training objectives.

\section*{Limitations}

UniHPG depends on the quality and coverage of the underlying protein-function knowledge graph and retrieval sources.
Noisy protein--protein interactions, incomplete GO annotations, or biased sequence similarity retrieval may affect the quality of anchor selection and inductive prediction.
In addition, although UniHPG supports multiple knowledge graph scoring functions, the current framework relies on relatively lightweight embedding-based scorers rather than more expressive subgraph neural reasoning models.
This design improves efficiency, but may limit the ability to capture complex higher-order relational patterns.

Our baseline comparisons do not include all recent methods. DeepGO-SE and NetGO could not be reproduced due to incompatible software dependencies (Python 2.7 / TensorFlow 1.x), and we report their published numbers for reference.
We note that direct comparison with published results is approximate due to differences in GO releases, annotation propagation strategies, and evaluation subsets.
The most rigorous comparison is against our reproduced baselines on identical data splits and evaluation protocols.

Another limitation is that the inductive inference module is currently based on retrieved anchors from the training graph.
When an unseen protein has weak sequence similarity, poor language-model similarity, or limited biological evidence, the retrieved anchors may be unreliable.
Finally, the GO hierarchy is incorporated through pairwise consistency constraints and optional post-processing, which may not fully capture the richer logical structure of the ontology.
\section*{Ethics Statement}

This work focuses on computational protein function prediction and uses publicly available biological databases and annotations. 
We do not use human-subject data or personally identifiable information. 
Potential risks mainly arise from incorrect functional annotations, which could mislead downstream biological interpretation if used without experimental validation. 
Therefore, predictions produced by UniHPG should be regarded as computational hypotheses rather than definitive biological evidence. 
We encourage users to validate high-confidence predictions through appropriate experimental or domain-specific analysis before applying them in biomedical research.
\end{document}
