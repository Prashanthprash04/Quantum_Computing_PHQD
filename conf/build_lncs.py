import re
code=open('build_conf.py').read()
exec(code[:code.index('front=r"""')])
newpipe=r"""\begin{figure}[H]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  box/.style={draw,rounded corners=2pt,minimum height=0.95cm,minimum width=2.25cm,align=center,font=\scriptsize},
  data/.style={box,dashed},
  quant/.style={box,thick,fill=black!18},
  arr/.style={-{Stealth[length=1.8mm]},thick}]
\node[data] (img) at (0,0) {Fashion-MNIST\\image $1{\times}28{\times}28$};
\node[box] (enc) at (2.7,0) {Conv-AE\\encoder};
\node[data] (lat) at (5.4,0) {Latent map $z$\\$64{\times}7{\times}7$};
\node[box] (noi) at (8.1,0) {Add noise\\$\tilde z=z+\sigma\epsilon$, $\sigma=0.3$};
\node[box] (pat) at (10.8,0) {Overlapping\\$2{\times}2$ patches, $36{\times}256$};
\draw[arr] (img)--(enc); \draw[arr] (enc)--(lat); \draw[arr] (lat)--(noi); \draw[arr] (noi)--(pat);
\node[box] (pre) at (0,-3.1) {Pre-projection\\$256\rightarrow n$ angles};
\node[quant] (pqc) at (2.7,-3.1) {\textbf{PQC}\\$R_Y$, CNOT ring,\\Rot, $\langle Z\rangle$};
\node[box] (post) at (5.4,-3.1) {Post-projection\\+ residual path};
\node[box] (fold) at (8.1,-3.1) {Fold-back\\(average overlaps)};
\draw[arr] (pre)--(pqc); \draw[arr] (pqc)--(post); \draw[arr] (post)--(fold);
\draw[arr] (pat.south) -- ++(0,-0.95) -| (pre.north);
\node[draw,dashed,rounded corners=4pt,fit=(pre)(pqc)(post),inner sep=6pt,label={[font=\scriptsize\itshape]above:Hybrid denoiser (EPQD), applied to every patch}] {};
\node[box] (stc) at (8.1,-5.3) {StitchingCNN\\(optional)};
\node[box] (dec) at (5.4,-5.3) {Conv-AE\\decoder};
\node[data] (out) at (2.7,-5.3) {Denoised\\image};
\draw[arr] (fold)--(stc); \draw[arr] (stc)--(dec); \draw[arr] (dec)--(out);
\end{tikzpicture}}
\caption{Overall pipeline of the proposed PHQD framework (dashed boxes: data, plain boxes: classical blocks, shaded box: quantum circuit). The MLP and U-Net baselines replace the hybrid denoiser.}
\label{fig:architecture}
\end{figure}
"""
b=re.sub(r'\\begin\{figure\}\[H\]\n\\centering\n\\resizebox.*?\\label\{fig:architecture\}\n\\end\{figure\}\n',lambda m:newpipe,b,flags=re.S)
assert b.count('label{fig:architecture}')==1
front=r"""\begin{filecontents*}[overwrite]{references.bib}
"""+open('references.bib').read()+r"""\end{filecontents*}
\documentclass{llncs}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\usepackage{float}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit}
\usepackage{quantikz}
\usepackage{fancyhdr}
\usepackage{url}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\Urlmuskip=0mu plus 2mu\relax
\def\UrlBreaks{\do\/\do\-\do\_\do\.}

% headings: a different size and style for each level
\makeatletter
\renewcommand\section{\@startsection{section}{1}{\z@}{-18pt \@plus -4pt \@minus -4pt}{10pt \@plus 4pt \@minus 4pt}{\normalfont\Large\bfseries\sffamily}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-13pt \@plus -4pt \@minus -4pt}{7pt \@plus 4pt \@minus 4pt}{\normalfont\large\bfseries}}
\renewcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}{-10pt \@plus -4pt \@minus -4pt}{5pt \@plus 4pt \@minus 4pt}{\normalfont\normalsize\bfseries\itshape}}
\makeatother

% running header (set \runheadfalse if the conference does not allow it); page number in the footer
\newif\ifrunhead
\runheadtrue
\setlength{\headheight}{14pt}
\pagestyle{fancy}
\fancyhf{}
\ifrunhead
  \fancyhead[L]{\footnotesize\itshape B. Suhas et al.}
  \fancyhead[R]{\footnotesize\itshape Patch-Based Hybrid Quantum--Classical Latent Denoising}
\fi
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\thepage}\renewcommand{\headrulewidth}{0pt}}

\newcommand{\safeimg}[2]{\IfFileExists{#2}{\includegraphics[width=#1]{#2}}{\fbox{\parbox{0.9\linewidth}{\centering\vspace{2.5cm}\textbf{[Upload \detokenize{#2} to the Overleaf project]}\vspace{2.5cm}}}}}

\begin{document}
\thispagestyle{plain}
\title{PHQD: A Patch-Based Hybrid Quantum--Classical Framework for Latent Image Denoising}
\author{B. Suhas\inst{1} \and C. Vinay Raj\inst{1} \and Guru Prasad\inst{1} \and Hosalli Prashanth\inst{1} \and Srinath Devale\inst{1}}
\institute{Department of Artificial Intelligence and Machine Learning,\\
Ballari Institute of Technology and Management, Ballari 583104, India\\
\texttt{3br23ai022@bitm.edu.in, 3br23ai029@bitm.edu.in, 3br23ai051@bitm.edu.in,}\\
\texttt{3br23ai057@bitm.edu.in, srinath.d@bitm.edu.in}}
\maketitle

\begin{abstract}
"""+abs_.group(1)+r"""

\keywords{"""+abs_.group(2).replace(', ',' \\and ')+r"""}
\end{abstract}

"""
tail=r"""
\bibliographystyle{splncs04}
\bibliography{references}

\end{document}
"""
b=re.sub(r'\\includegraphics\[width=([^\]]*)\]\{([^}]*)\}',r'\\safeimg{\1}{\2}',b)
open('main_lncs_v2.tex','w').write(front+b+tail)
