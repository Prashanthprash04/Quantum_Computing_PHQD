import re
src=open('../sn/main_sn.tex').read()
body=src[src.index('\\section{Introduction}'):src.index('\\begin{thebibliography}')]
abs_=re.search(r'\\abstract\{(.*?)\}\n\n\\keywords\{(.*?)\}',src,re.S)

pipeline=r"""\begin{figure}[H]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  box/.style={draw,rounded corners=2pt,minimum height=1.05cm,minimum width=2.3cm,align=center,font=\footnotesize},
  data/.style={box,dashed},
  quant/.style={box,thick,fill=black!18},
  arr/.style={-{Stealth[length=2mm]},thick}]
% row 1
\node[data] (img) at (0,0) {Fashion-MNIST\\image\\$1{\times}28{\times}28$};
\node[box] (enc) at (3,0) {Conv-AE\\encoder};
\node[data] (lat) at (6,0) {Latent map $z$\\$64{\times}7{\times}7$};
\node[box] (noi) at (9,0) {Add noise\\$\tilde z=z+\sigma\epsilon$\\$\sigma=0.3$};
\node[box] (pat) at (12,0) {Overlapping\\$2{\times}2$ patches\\$36{\times}256$};
\draw[arr] (img)--(enc); \draw[arr] (enc)--(lat); \draw[arr] (lat)--(noi); \draw[arr] (noi)--(pat);
% row 2
\node[box] (pre) at (0,-3.4) {Pre-projection\\$256\rightarrow n$\\angles};
\node[quant] (pqc) at (2.9,-3.4) {\textbf{PQC}\\$R_Y$, CNOT ring,\\Rot, $\langle Z\rangle$};
\node[box] (post) at (5.8,-3.4) {Post-projection\\+ residual\\path};
\node[box] (fold) at (8.7,-3.4) {Fold-back\\(average\\overlaps)};
\node[box] (stc) at (11.6,-3.4) {StitchingCNN\\(optional)};
\node[box] (dec) at (14.5,-3.4) {Conv-AE\\decoder};
\node[data] (out) at (17.4,-3.4) {Denoised\\image};
\draw[arr] (pre)--(pqc); \draw[arr] (pqc)--(post); \draw[arr] (post)--(fold);
\draw[arr] (fold)--(stc); \draw[arr] (stc)--(dec); \draw[arr] (dec)--(out);
\draw[arr] (pat.south) -- ++(0,-0.95) -| (pre.north);
\node[draw,dashed,rounded corners=4pt,fit=(pre)(pqc)(post),inner sep=7pt,label={[font=\footnotesize\itshape]above:Hybrid denoiser (EPQD), applied to every patch}] (hyb) {};
% legend
\node[data,minimum width=0.8cm,minimum height=0.4cm] (l1) at (3.2,-5.7) {};
\node[font=\footnotesize,right=1pt of l1] {Data};
\node[box,minimum width=0.8cm,minimum height=0.4cm] (l2) at (6.2,-5.7) {};
\node[font=\footnotesize,right=1pt of l2] {Classical};
\node[quant,minimum width=0.8cm,minimum height=0.4cm] (l3) at (9.5,-5.7) {};
\node[font=\footnotesize,right=1pt of l3] {Quantum circuit};
\end{tikzpicture}}
\caption{Overall pipeline of the proposed PHQD framework. The MLP and U-Net baselines replace the hybrid denoiser.}
\label{fig:architecture}
\end{figure}
"""
circuit=r"""\begin{figure}[H]
\centering
\begin{quantikz}[row sep=0.45cm,column sep=0.35cm]
\lstick{$q_0$} & \gate{R_Y(a_0)} & \ctrl{1}\gategroup[4,steps=5,style={dashed,rounded corners,inner sep=4pt},label style={label position=below,anchor=north,yshift=-0.15cm}]{repeated $L$ times} & \qw & \qw & \targ{} & \gate{\mathrm{Rot}} & \meter{Z}\\
\lstick{$q_1$} & \gate{R_Y(a_1)} & \targ{} & \ctrl{1} & \qw & \qw & \gate{\mathrm{Rot}} & \meter{Z}\\
\lstick{$q_2$} & \gate{R_Y(a_2)} & \qw & \targ{} & \ctrl{1} & \qw & \gate{\mathrm{Rot}} & \meter{Z}\\
\lstick{$q_3$} & \gate{R_Y(a_3)} & \qw & \qw & \targ{} & \ctrl{-3} & \gate{\mathrm{Rot}} & \meter{Z}
\end{quantikz}
\caption{Parameterized quantum circuit of the 4-qubit EPQD models: angle encoding, then $L$ layers of a CNOT ring and trainable \texttt{Rot} gates, then Pauli-$Z$ readout.}
\label{fig:circuit}
\end{figure}
"""
params=r"""\begin{table}[H]
\caption{Trainable parameters of each model, counted from the layer sizes in the code (normalisation layers included, running statistics excluded).}\label{tab:params}
\centering
\begin{tabular}{lrrr}
\toprule
\textbf{Model} & \textbf{Quantum} & \textbf{Classical} & \textbf{Total}\\
\midrule
EPQD-S (4q, 1 layer) & 12 & 199{,}172 & 199{,}184\\
EPQD-M (4q, 2 layers) & 24 & 199{,}172 & 199{,}196\\
EPQD-L (4q, 3 layers) & 36 & 199{,}172 & 199{,}208\\
EPQD-IQP (4q, 2 layers) & 24 & 199{,}172 & 199{,}196\\
EPQD-6Q-V2 (6q, 3 layers) & 54 & 235{,}142 & 235{,}196\\
MLP & 0 & 593{,}920 & 593{,}920\\
U-Net & 0 & 1{,}904{,}640 & 1{,}904{,}640\\
\bottomrule
\end{tabular}
\end{table}
"""
v2=r"""\subsection{EPQD-6Q-V2 and Training Behaviour}\label{subsec:v2}
Figure~\ref{fig:v2} shows the reconstructions of eight test images by the U-Net, the MLP, EPQD-L and EPQD-6Q-V2. All four denoisers recover the outlines and textures of the garments and remove most of the visible noise, and the differences between them are hard to judge by eye. We do not report numerical metrics for EPQD-6Q-V2 in Table~\ref{tab:results}, and therefore make no claim about its accuracy. Figure~\ref{fig:loss} shows the training loss of the EPQD models.

\begin{figure}[H]
\centering
\includegraphics[width=0.98\textwidth]{PHQD_V2_comparison.png}
\caption{Reconstructions by the classical baselines, EPQD-L and EPQD-6Q-V2 for eight test images.}
\label{fig:v2}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{epqd_loss_curves.png}
\caption{Training loss curves of the EPQD models.}
\label{fig:loss}
\end{figure}

"""
cost=r"""\subsection{Computational Cost}\label{subsec:cost}
Table~\ref{tab:params} counts the trainable parameters of each model. The circuit is the smallest part of every hybrid model: it has 12, 24 and 36 weights in the one-, two- and three-layer 4-qubit versions and 54 in the 6-qubit version, against about 199{,}000 classical weights in the 4-qubit models and 235{,}000 in EPQD-6Q-V2. This is below 0.03\% of all parameters. The hybrid models are also smaller than the baselines, since the MLP has about 594{,}000 parameters and the U-Net about 1.9 million.

The quantum cost comes from the simulator. A state vector of $n$ qubits has $2^n$ amplitudes, so the 4-qubit circuits use 16 amplitudes and the 6-qubit circuit uses 64. Every image gives 36 patches, and all patches of a batch are passed to the simulator together instead of one circuit call per patch. On real hardware each patch would need its own circuit executions, and the 36 patches per image would multiply the number of shots. We did not record wall-clock time or memory use during our runs, so we make no claim about speed.

"""

b=body
b=re.sub(r'\\begin\{figure\*\}\[t\]\n\\centering\n\\includegraphics\[width=0\.92\\textwidth\]\{phqd_architecture_bw\.png\}.*?\\end\{figure\*\}\n',lambda m:pipeline,b,flags=re.S)
b=re.sub(r'\\begin\{figure\*\}\[t\]\n\\centering\n\\includegraphics\[width=0\.72\\textwidth\]\{PHQD_full_comparison\.png\}.*?\\end\{figure\*\}\n',
 lambda m:"\\begin{figure}[H]\n\\centering\n\\includegraphics[width=0.95\\textwidth]{PHQD_full_comparison.png}\n\\caption{Reconstructions of the original image, the noisy latent, the classical baselines and the EPQD variants.}\n\\label{fig:qualitative}\n\\end{figure}\n",b,flags=re.S)
b=re.sub(r'\\begin\{figure\}\[t\]\n\\centering\n\\includegraphics\[width=0\.95\\textwidth\]\{pqc_circuit_diagram\.png\}.*?\\end\{figure\}\n',lambda m:circuit,b,flags=re.S)
b=re.sub(r'\\begin\{table\}\[t\]\n\\caption\{Trainable parameters of each model.*?\\end\{table\}\n',lambda m:params,b,flags=re.S)
# drop unsupported subsections
i=b.index('\\subsection{Results per Class}');j=b.index('\\subsection{EPQD-6Q-V2 and Training Behaviour}');k=b.index('\\subsection{Computational Cost}')
b=b[:i]+v2+cost+b[b.index('\\section{Discussion}'):]
b=b.replace('\\FloatBarrier\n','')
b=b.replace('\\section{Results and Discussion}','\\section{Results}')
b=b.replace('\\textbf{[TODO: describe each author\'s contribution.]}','All authors contributed to the study design, the implementation, the experiments and the writing of the manuscript.')
b=b.replace('[t]','[H]')
b=b.replace('EPQD-6Q-V2 & -- & -- & -- & --\\\\\n','')
# text edits
R=[('using classical baselines and ablation tests, how strongly','using classical baselines and a model-size analysis, how strongly'),
('\\item An evaluation protocol with circuit-removal ablations, noise-level sweeps and repeated runs, which separates the effect of the circuit from that of the classical layers.','\\item A parameter count showing that the circuit holds less than 0.03\\% of the trainable weights of every hybrid model, which frames how its contribution should be judged.'),
('which is why we add strong classical baselines and a circuit-removal ablation.','which is why we add strong classical baselines and compare model sizes.'),
('and by measuring the effect of removing the circuit.','and by comparing the model sizes.'),
('whereas the classical projections contain tens or hundreds of thousands.','whereas the classical layers contain about 200{,}000 (Table~\\ref{tab:params}).'),
('The circuit-removal ablation (Section~\\ref{subsec:ablation}) is the direct test of this explanation.','A circuit-removal ablation would test this explanation directly and is left for future work.'),
('and the circuit has only four qubits to carry 256 patch values.','and the circuit has only four qubits to carry 256 patch values; its 12 to 36 weights are about 0.006\\% of the 199{,}000 trainable weights of the 4-qubit models.'),
('Repeating the experiments with several random seeds','We also did not run a circuit-removal ablation, a noise-level sweep or a class-wise analysis, and we do not report numerical metrics for EPQD-6Q-V2. Repeating the experiments with several random seeds'),
('\\bmhead{Supplementary information}','\\section*{Supplementary Information}'),
('\\backmatter\n',''),
('Section~\\ref{sec:results} reports the results, Section','Section~\\ref{sec:results} reports the results, Section'),
]
for a,c in R:
    assert a in b or a.startswith('Section'),a[:50]
    b=b.replace(a,c)
b=b.replace('a circuit-removal ablation, noise-level sweeps','a circuit-removal ablation, noise-level sweeps')

front=r"""\documentclass[11pt,a4paper,oneside]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=2.5cm]{geometry}
\usepackage{graphicx}
\usepackage{float}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{array}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit}
\usepackage{quantikz}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage{url}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}

% ---- headings: different size and style for each level ----
\titleformat{\section}{\Large\bfseries\sffamily}{\thesection}{0.7em}{}
\titleformat{\subsection}{\large\bfseries\sffamily}{\thesubsection}{0.6em}{}
\titleformat{\subsubsection}{\normalsize\bfseries\itshape}{\thesubsubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{16pt}{8pt}
\titlespacing*{\subsection}{0pt}{12pt}{6pt}

% ---- running header (set \runheadfalse if the conference does not allow it) ----
\newif\ifrunhead
\runheadtrue
\pagestyle{fancy}
\fancyhf{}
\ifrunhead
  \fancyhead[L]{\small\itshape B. Suhas et al.}
  \fancyhead[R]{\small\itshape Patch-Based Hybrid Quantum--Classical Latent Denoising}
\fi
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\thepage}\renewcommand{\headrulewidth}{0pt}}

\setlength{\parindent}{1.2em}
\setlength{\parskip}{3pt}

\begin{document}
\thispagestyle{plain}
\begin{center}
{\LARGE\bfseries\sffamily PHQD: A Patch-Based Hybrid Quantum--Classical\\[2pt] Framework for Latent Image Denoising\par}
\vspace{1.2em}
{\large B. Suhas, C. Vinay Raj, Guru Prasad, Hosalli Prashanth, Srinath Devale\par}
\vspace{0.6em}
{\small Department of Artificial Intelligence and Machine Learning,\\
Ballari Institute of Technology and Management, Ballari 583104, Karnataka, India\\[3pt]
\texttt{3br23ai022@bitm.edu.in, 3br23ai029@bitm.edu.in, 3br23ai051@bitm.edu.in,}\\
\texttt{3br23ai057@bitm.edu.in, srinath.d@bitm.edu.in}\par}
\end{center}
\vspace{0.8em}
\begin{abstract}
"""+abs_.group(1)+r"""
\end{abstract}
\noindent\textbf{Keywords:} """+abs_.group(2)+"\n\n"
tail=r"""
\bibliographystyle{unsrt}
\bibliography{references}

\end{document}
"""
open('main_conf.tex','w').write(front+b+tail)
