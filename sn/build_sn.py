R=lambda f:open(f).read()

front=r"""\documentclass[sn-mathphys,Numbered]{sn-jnl}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{amsthm}
\usepackage{mathrsfs}
\usepackage[title]{appendix}
\usepackage{xcolor}
\usepackage{textcomp}
\usepackage{manyfoot}
\usepackage{booktabs}
\usepackage{array}
\usepackage{algorithm}
\usepackage{algorithmicx}
\usepackage{algpseudocode}
\usepackage{placeins}
\raggedbottom

\begin{document}

\title[PHQD: Patch-Based Hybrid Quantum--Classical Latent Denoising]{PHQD: A Patch-Based Hybrid Quantum--Classical Framework for Latent Image Denoising}

\author*[1]{\fnm{B.} \sur{Suhas}}\email{3br23ai022@bitm.edu.in}
\author[1]{\fnm{C.} \sur{Vinay Raj}}\email{3br23ai029@bitm.edu.in}
\author[1]{\fnm{Guru} \sur{Prasad}}\email{3br23ai051@bitm.edu.in}
\author[1]{\fnm{Hosalli} \sur{Prashanth}}\email{3br23ai057@bitm.edu.in}
\author[1]{\fnm{Srinath} \sur{Devale}}\email{devalesrinath@gmail.com}

\affil*[1]{\orgdiv{Department of Artificial Intelligence and Machine Learning}, \orgname{Ballari Institute of Technology and Management}, \orgaddress{\city{Ballari}, \postcode{583104}, \state{Karnataka}, \country{India}}}

\abstract{Latent-space image denoising lowers computational cost by working on compact autoencoder features, and parameterized quantum circuits (PQCs) are increasingly used as trainable parts of such models. Because near-term quantum devices offer only a few qubits, it is unclear how much a quantum layer contributes to denoising compared with the classical layers around it, and existing quantum diffusion studies are limited to small images or lack strong classical baselines. We present PHQD, a patch-based hybrid quantum--classical framework for denoising the latent representation of Fashion-MNIST images. A convolutional autoencoder maps each image to a $64\times7\times7$ latent map, which is corrupted with Gaussian noise ($\sigma=0.3$) and split into 36 overlapping $2\times2$ patches. A classical network converts each patch into rotation angles, a PQC processes them, and a second classical network rebuilds the patch before the patches are averaged and decoded. We compare four 4-qubit configurations and a 6-qubit variant with data re-uploading against MLP and U-Net baselines. On 32 test images, the noisy input reaches 23.80~dB PSNR (MSE 0.00416). The best 4-qubit model, EPQD-L, reaches 25.32~dB (MSE 0.00294), while the MLP reaches 26.12~dB (MSE 0.00245). The U-Net obtains the best FID (51.2), the EPQD models about 70, and the noisy input 89.7. Increasing the circuit depth from one to three layers lowers the MSE only from 0.00300 to 0.00294. These results show that hybrid denoising is feasible, but that strong classical baselines and circuit-removal tests are needed before an improvement is credited to the quantum circuit.}

\keywords{Quantum machine learning, Parameterized quantum circuits, Latent image denoising, Hybrid quantum--classical learning, Ablation study}

\maketitle
"""

intro=r"""\section{Introduction}\label{sec:intro}
Image denoising, the recovery of a clean image from a corrupted observation, is a basic problem in computer vision and the core learning step of denoising diffusion models~\cite{ho}. Deep convolutional networks now give strong denoising results~\cite{dncnn}, but operating directly on pixels is computationally expensive. Latent-space methods therefore first compress images with an autoencoder and process the compact representation instead~\cite{rombach}. In parallel, variational quantum algorithms have made parameterized quantum circuits (PQCs) a common building block of hybrid quantum--classical learning~\cite{cerezo,benedetti}, which raises the question whether such circuits can be useful components of image reconstruction models.

The specific problem addressed in this work is the removal of Gaussian noise from the latent representation of an image using a model that contains a PQC. Noisy intermediate-scale quantum (NISQ) devices provide few qubits and are sensitive to noise~\cite{preskill}, whereas even the latent map of a $28\times28$ image in our autoencoder holds $64\times7\times7=3{,}136$ values. The representation must therefore be divided and strongly compressed before it can be encoded into a circuit. This compression, the data encoding and the measurement scheme all limit what the quantum layer can express~\cite{havlicek,schuld}, and deep circuits can be hard to train~\cite{mcclean}.

Quantum circuits have already been used in generative and denoising models. Quantum diffusion models have been studied for image data~\cite{kolle,cacioppo} and quantum data~\cite{zhang}, and quantum generative adversarial networks have generated small digit images on hardware~\cite{huang}. These studies, however, work on small images or on different tasks, and none of them examines which part of a hybrid model is responsible for its result. A large benchmarking study of quantum classifiers found that conclusions depend strongly on the baselines and that removing quantum properties does not necessarily reduce performance~\cite{bowles}. For patch-based latent denoising, the effects of circuit depth, encoding and readout, and the dependence of the model on its quantum layer, have not been examined closely. This is the research gap of this paper.

The gap matters because quantum resources are scarce and costly to simulate or access. In our model the classical layers contain thousands of times more trainable parameters than the circuit, so without strong baselines and ablation tests, an improvement caused by a wider classical network or an extra refinement stage may wrongly be credited to the quantum layer.

We therefore present PHQD, a patch-based hybrid quantum--classical framework for latent image denoising on Fashion-MNIST~\cite{fmnist}. A convolutional autoencoder produces the latent map, which is corrupted with Gaussian noise and divided into overlapping patches. A classical network converts each patch into rotation angles, a PQC processes them, and the output is mapped back to patch space; the patches are then recombined and decoded. The objectives of this study are:
\begin{enumerate}
\item To design a modular hybrid pipeline for patch-wise denoising of latent image representations.
\item To compare the effects of circuit depth, data encoding and measurement strategy across several quantum configurations.
\item To determine, using classical baselines and ablation tests, how strongly performance depends on the quantum layer.
\end{enumerate}

The main contributions of this paper are:
\begin{itemize}
\item An end-to-end implementation combining a convolutional autoencoder, overlapping patch processing, a batched PQC denoiser and a stitching network.
\item A comparison of four 4-qubit configurations and a 6-qubit model that uses data re-uploading, three-basis measurement and joint refinement.
\item An evaluation on held-out Fashion-MNIST images against MLP and U-Net baselines using MSE, PSNR, SSIM and FID.
\item An evaluation protocol with circuit-removal ablations, noise-level sweeps and repeated runs, which separates the effect of the circuit from that of the classical layers.
\end{itemize}
The main numerical finding is that all hybrid models improve on the noisy input (PSNR 23.80~dB to about 25.3~dB), but the classical MLP is better (26.12~dB), so the circuit alone does not explain the gain.

The rest of this paper is organized as follows. Section~\ref{sec:related} reviews related work, and Section~\ref{sec:prelim} introduces the background concepts. Section~\ref{sec:method} describes the PHQD framework, and Section~\ref{sec:setup} presents the experimental setup. Section~\ref{sec:results} reports the results, Section~\ref{sec:discussion} discusses them, Section~\ref{sec:limitations} lists the limitations, and Section~\ref{sec:conclusion} concludes the paper.

"""

related=r"""\section{Related Work}\label{sec:related}
\textbf{Classical denoising and latent diffusion.} Zhang et al.~\cite{dncnn} trained a deep residual convolutional network to predict the noise in an image and obtained strong results for Gaussian denoising, but the network works on full-resolution pixels and has no latent compression. Ho et al.~\cite{ho} showed that learning to reverse a gradual noising process gives high-quality image synthesis, and Rombach et al.~\cite{rombach} made this cheaper by denoising the latent space of an autoencoder with a U-Net~\cite{unet}. Both are fully classical and need large networks. We adopt only the idea of denoising a latent representation, and we use the U-Net as a convolutional baseline.

\textbf{Quantum generative and diffusion models.} K\"olle et al.~\cite{kolle} replaced the denoiser of a diffusion model by a dense quantum circuit with about 1,000 parameters and found that it beats equal-size classical networks on $8\times8$ MNIST, although a much larger U-Net is still best. Cacioppo et al.~\cite{cacioppo} used quantum circuits as the denoiser and found that working on autoencoder latents gives far better FID than a fully quantum model, but only on small MNIST images and with a mostly qualitative classical comparison. Zhang et al.~\cite{zhang} studied the generation of quantum states by quantum diffusion, and Parigi et al.~\cite{parigi} proposed to use quantum noise itself as the driver of diffusion; both address quantum data or toy problems rather than images. Lloyd and Weedbrook~\cite{lloyd} introduced quantum generative adversarial learning and analysed it theoretically, and Huang et al.~\cite{huang} generated small digit images with a quantum GAN on a superconducting processor, which required very small images and few qubits. These works show that quantum circuits can be trained for generation and denoising, and they motivate our use of a latent representation to reduce the data size. None of them is a patch-based latent image denoiser, and none removes the circuit to test its role.

\textbf{Quantum and hybrid models for images.} Romero et al.~\cite{romero} proposed quantum autoencoders that compress quantum states, and Cong et al.~\cite{cong} introduced quantum convolutional neural networks that need only a logarithmic number of parameters for quantum phase recognition. Both work on quantum data. For classical images, Henderson et al.~\cite{henderson} used random quantum circuits as local ``quanvolutional'' filters for classification, and Mari et al.~\cite{mari} showed that a pre-trained classical network followed by a variational circuit can be trained as a hybrid classifier. These studies are about classification, but they show the same hybrid structure that we use, where classical layers prepare the input of a small circuit. Our work applies it to a regression task, the denoising of local latent patches.

\textbf{Circuit design and trainability.} Feature-map encodings~\cite{havlicek} and data re-uploading~\cite{schuld,salinas} increase what a circuit can represent, and we use both ideas. Sim et al.~\cite{sim} and Du et al.~\cite{du} studied the expressibility of parameterized circuits and showed that it depends on depth and entanglement, which motivates our comparison of one to three layers. Deep random circuits can have vanishing gradients~\cite{mcclean}, local cost functions in shallow circuits avoid this~\cite{cerezo2}, and hardware noise can also flatten the training landscape~\cite{wang2}, so we keep our circuits shallow and use a hardware-efficient ring-and-rotation structure of the kind demonstrated by Kandala et al.~\cite{kandala}. Finally, Bowles et al.~\cite{bowles} found that simple classical models often beat quantum ones and that removing entanglement often does not hurt, which is why we add strong classical baselines and a circuit-removal ablation.

\textbf{Summary.} Earlier work shows that quantum denoisers are possible, but it works on small images or other data types and does not tell which part of a hybrid model gives the gain. PHQD fills this gap by comparing several circuit designs with classical baselines on patch-wise latent denoising and by measuring the effect of removing the circuit. Table~\ref{tab:related} summarises the closest studies.

\begin{table}[t]
\caption{Summary of closely related studies.}\label{tab:related}
\centering\scriptsize
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.17\textwidth}>{\raggedright\arraybackslash}p{0.22\textwidth}>{\raggedright\arraybackslash}p{0.27\textwidth}>{\raggedright\arraybackslash}p{0.27\textwidth}@{}}
\toprule
Study & Method & Limitation & Relevance to PHQD\\
\midrule
Rombach et al.~\cite{rombach} & Classical latent diffusion & No quantum component & Idea of latent denoising\\
K\"olle et al.~\cite{kolle} & Circuits in diffusion & Small MNIST; larger U-Net still best & Compares circuits with classical networks\\
Cacioppo et al.~\cite{cacioppo} & Circuit denoiser, latent variant & Small scale; limited classical comparison & Shows value of latents\\
Zhang et al.~\cite{zhang} & Step-wise quantum diffusion & Quantum data; few qubits & Quantum denoising steps\\
Henderson et al.~\cite{henderson} & Quanvolutional filters & Classification only & Local quantum feature extraction\\
Mari et al.~\cite{mari} & Classical network + circuit & Classification only & Hybrid structure\\
Bowles et al.~\cite{bowles} & Large benchmarking study & Classification only & Baselines and ablation\\
\bottomrule
\end{tabular}
\end{table}

"""

prelim=r"""\section{Preliminaries}\label{sec:prelim}
This section gives the background concepts used by PHQD.

\subsection{Latent Denoising}\label{subsec:latent}
A convolutional autoencoder compresses an image $x\in\mathbb{R}^{28\times28}$ into a latent map $z=E(x)\in\mathbb{R}^{64\times7\times7}$ and rebuilds it as $\hat x=D(z)$~\cite{rombach}. As in diffusion models~\cite{ho}, the latent map is corrupted with Gaussian noise,
\begin{equation}
    \tilde z=z+\sigma\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),
    \label{eq:noise}
\end{equation}
and a denoiser $f_\theta$ is trained to recover $z$ by minimising the mean squared error (MSE),
\begin{equation}
    \mathcal{L}(\theta)=\mathbb{E}\left[\left\|f_\theta(\tilde z)-z\right\|_2^2\right].
    \label{eq:loss}
\end{equation}
Because the latent map has 3{,}136 values, it is split into $2\times2$ windows with stride one, giving 36 overlapping patches of 256 values. Each patch is denoised separately, and the overlapping estimates are averaged when the map is reassembled.

\subsection{Parameterized Quantum Circuits}\label{subsec:pqc}
A qubit is a two-level quantum system, and a gate such as $R_Y(\theta)=e^{-i\theta Y/2}$ changes its state according to a number $\theta$. A CNOT gate entangles two qubits. A parameterized quantum circuit (PQC) encodes data as gate angles (angle encoding), applies layers of trainable gates, and returns expectation values of observables~\cite{cerezo,benedetti}. With $n$ qubits and $L$ layers, our ansatz is
\begin{equation}
    U(a,\phi)=\prod_{l=1}^{L}\left[\bigotimes_{i=1}^{n}\mathrm{Rot}(\phi_{l,i})\right]\mathrm{CNOT}_{\mathrm{ring}}\ \bigotimes_{i=1}^{n}R_Y(a_i),
    \label{eq:ansatz}
\end{equation}
where $\mathrm{CNOT}_{\mathrm{ring}}$ links each qubit to its neighbour in a ring and $\mathrm{Rot}$ is a general single-qubit rotation with three parameters. The outputs are Pauli-$Z$ expectation values,
\begin{equation}
    q_i=\langle 0|\,U^\dagger(a,\phi)\,Z_i\,U(a,\phi)\,|0\rangle\in[-1,1].
    \label{eq:pqc}
\end{equation}
The weights $\phi$ are trained by gradient descent. On hardware, gradients can be obtained with the parameter-shift rule~\cite{schuld2}; in our simulation we use backpropagation through the state vector. We keep the circuits shallow because deep ones can have vanishing gradients~\cite{mcclean}.

Three encoding choices are compared. Angle encoding sets one rotation per feature. The IQP-style encoding~\cite{havlicek} adds two-qubit interactions between features. Data re-uploading repeats the encoding in every layer and increases what the model can represent~\cite{schuld,salinas}. Measuring $X$, $Y$ and $Z$ on each qubit instead of $Z$ only triples the number of outputs.

\subsection{Evaluation Metrics}\label{subsec:metrics}
Decoded images are mapped to $[0,1]$ before evaluation. The peak signal-to-noise ratio is
\begin{equation}
    \mathrm{PSNR}=10\log_{10}\frac{1}{\mathrm{MSE}},\qquad
    \mathrm{MSE}=\frac{1}{N}\sum_{i=1}^{N}(x_i-\hat x_i)^2.
    \label{eq:psnr}
\end{equation}
The structural similarity index (SSIM) compares local luminance, contrast and structure~\cite{wang},
\begin{equation}
    \mathrm{SSIM}(x,y)=\frac{(2\mu_x\mu_y+c_1)(2\sigma_{xy}+c_2)}{(\mu_x^2+\mu_y^2+c_1)(\sigma_x^2+\sigma_y^2+c_2)}.
    \label{eq:ssim}
\end{equation}
The Fr\'echet Inception Distance (FID) compares the Inception-V3 feature statistics of real and generated images~\cite{fid},
\begin{equation}
    \mathrm{FID}=\|\mu_r-\mu_g\|_2^2+\operatorname{Tr}\!\left(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\right).
    \label{eq:fid}
\end{equation}
Lower MSE and FID and higher PSNR and SSIM are better.

"""

meth=R('methodology_short.tex').replace('phqd_architecture.png','phqd_architecture_bw.png')
old=R('sn/main_sn_v1.tex')
meth_extra=old[old.index('\\subsection{Algorithms}'):old.index('\\section{Experimental Setup}')]
res_extra=old[old.index('\\subsection{Ablation Study}'):old.index('\\subsection{Computational Cost}')]

setup=R('experimental_setup_short.tex')
setup=setup.replace('The models are written in PyTorch (2.1 or later), and the circuits in PennyLane (0.40 or later)',
  'The models are written in PyTorch~\\cite{paszke} (2.1 or later), and the circuits in PennyLane~\\cite{bergholm} (0.40 or later)')
setup=setup.replace('All models use Adam with cosine annealing','All models use Adam~\\cite{kingma} with cosine annealing')
setup=setup.replace('[hardware description]','\\textbf{[TODO: CPU/GPU model, RAM and operating system]}')

res=R('results_short.tex')
res=res.split('\\FloatBarrier\n\\subsection{Discussion}')[0].replace('\\providecommand{\\FloatBarrier}{\\clearpage}\n','').replace('% Works with or without the placeins package: falls back to \\clearpage.\n','')
perclass=r"""\subsection{Results per Class}\label{subsec:perclass}
Fashion-MNIST has ten classes with different textures, such as plain trousers and patterned shirts. Table~\ref{tab:perclass} reports the image PSNR of each class to show where the denoisers differ. \textbf{TODO: compute the PSNR per class on the test images.}

\begin{table}[t]
\caption{Image PSNR (dB) per Fashion-MNIST class.}\label{tab:perclass}
\centering\scriptsize
\begin{tabular}{lcccccccccc}
\toprule
\textbf{Model} & T-shirt & Trouser & Pullover & Dress & Coat & Sandal & Shirt & Sneaker & Bag & Boot\\
\midrule
Noisy latent & -- & -- & -- & -- & -- & -- & -- & -- & -- & --\\
MLP & -- & -- & -- & -- & -- & -- & -- & -- & -- & --\\
U-Net & -- & -- & -- & -- & -- & -- & -- & -- & -- & --\\
EPQD-L & -- & -- & -- & -- & -- & -- & -- & -- & -- & --\\
\bottomrule
\end{tabular}
\end{table}

"""
comp=r"""\FloatBarrier
\subsection{Computational Cost}\label{subsec:cost}
All circuits are simulated on the classical \texttt{default.qubit} simulator with batched evaluation and backpropagation, which avoids one circuit call per patch. No physical quantum hardware was used. Table~\ref{tab:cost} lists the cost of each model. \textbf{TODO: measure training time, inference time per image and peak memory from your logs.}

\begin{table}[t]
\caption{Computational cost of the denoisers.}\label{tab:cost}
\centering
\begin{tabular}{lccc}
\toprule
\textbf{Model} & \textbf{Training time} & \textbf{Inference / image} & \textbf{Memory}\\
\midrule
MLP & -- & -- & --\\
U-Net & -- & -- & --\\
EPQD-S / M / L (4q) & -- & -- & --\\
EPQD-6Q-V2 (6q) & -- & -- & --\\
\bottomrule
\end{tabular}
\end{table}

"""
disc=r"""\section{Discussion}\label{sec:discussion}

\subsection{Interpretation of the Main Findings}
All denoisers improved on the noisy latent input, which confirms that the pipeline of patch extraction, projection, circuit, fold-back and decoding works. The MLP gave the best MSE, PSNR and SSIM, and the four EPQD models were second and close to each other, with EPQD-L the best of them (MSE 0.00294, PSNR 25.32~dB). The hybrid models therefore recover a large part of the gap between the noisy input (23.80~dB) and the clean autoencoder limit (35.85~dB), but not as much as the classical MLP (26.12~dB).

\subsection{Why the Hybrid Models Did Not Win}
A likely reason is that most of the learning happens in the classical layers. The pre- and post-projections and the linear residual path contain far more parameters than the circuit, and the circuit has only four qubits to carry 256 patch values. Going from one to three layers lowered the MSE only from 0.00300 to 0.00294, and the IQP-style encoding (0.00301) was no better than the ring circuit (0.00298), so extra circuit capacity added little. The circuit-removal ablation (Section~\ref{subsec:ablation}) is the direct test of this explanation.

\subsection{Comparison with Baselines and Previous Studies}
The result agrees with Bowles et al.~\cite{bowles}, who found that strong classical baselines are hard to beat. It is also consistent with K\"olle et al.~\cite{kolle}, where a larger classical U-Net remained best, and with Cacioppo et al.~\cite{cacioppo}, where working in a latent space helped more than a fully quantum model. Our study extends these results to a patch-based latent denoiser with a classical comparison by MSE, PSNR, SSIM and FID.

\subsection{Trade-offs and Unexpected Outcomes}
The U-Net had the highest MSE of the denoisers but the best FID (51.2), ahead of the MLP (58.4) and the EPQD models (about 70). A possible explanation is that the U-Net sees the whole latent map and so keeps global structure that FID is sensitive to, while patch-wise models do not, but this was not tested. Accuracy must also be weighed against cost: simulating the circuits needs state-vector computation that grows as $2^n$ with the number of qubits, so the hybrid models are costlier than the MLP without being more accurate. EPQD-6Q-V2 changes several design choices at once, so any gain over the 4-qubit models cannot be assigned to the qubit count alone.

\subsection{Implications}
For practitioners, the results suggest that a quantum layer should only be claimed to help after matched classical baselines and a circuit-removal test have been run. For future quantum denoisers, the main open question is whether the circuit can replace classical parameters at equal model size, which our study does not settle.

"""
tail=r"""\section{Limitations}\label{sec:limitations}
"""+R('limitations_short.tex').split('\n',1)[1].lstrip()+r"""
\section{Conclusion and Future Work}\label{sec:conclusion}
This paper addressed the removal of Gaussian noise from the latent representation of Fashion-MNIST images with a model that contains a parameterized quantum circuit, and asked how much the circuit contributes. We presented PHQD, a modular pipeline in which a convolutional autoencoder produces a $64\times7\times7$ latent map, overlapping $2\times2$ patches are denoised by hybrid models that combine classical projections with a PQC, and the patches are averaged and decoded. Four 4-qubit configurations and a 6-qubit model with data re-uploading and three-basis readout were compared with MLP and U-Net baselines.

On 32 test images, the noisy input reached an MSE of 0.00416 (23.80~dB). The best 4-qubit model, EPQD-L, reached 0.00294 (25.32~dB), and the MLP was better with 0.00245 (26.12~dB). The U-Net gave the best FID (51.2), against about 70 for the EPQD models and 89.7 for the noisy input. Circuit depth and the IQP-style encoding changed the results only slightly. The main contribution is therefore a reproducible hybrid latent-denoising pipeline together with an evaluation that shows why classical baselines and circuit-removal tests are needed before a gain is credited to the quantum layer.

The main limitations are the classical simulation, the small test batches and the single training run per model. Future work includes larger test sets, repeated runs with several seeds, other datasets and noise levels, a parameter-matched classical replacement for the circuit, a complete ablation of the 6-qubit model, and hardware-aware simulation with realistic noise followed by tests on real quantum devices.

\backmatter

\bmhead{Supplementary information}
Additional figures (autoencoder reconstructions, patch grids and per-model reconstructions) are available in the project repository.

\section*{Declarations}
\begin{itemize}
\item \textbf{Funding:} The authors received no funding for this work.
\item \textbf{Competing interests:} The authors have no competing interests to declare that are relevant to the content of this article.
\item \textbf{Data availability:} Fashion-MNIST is publicly available~\cite{fmnist}.
\item \textbf{Code availability:} The code is available at \url{https://github.com/Prashanthprash04/Quantum_Computing_PHQD}.
\item \textbf{Author contributions:} \textbf{[TODO: describe each author's contribution.]}
\end{itemize}

"""
bib=R('main_lncs.tex').split('\\begin{thebibliography}')[1].split('\\end{thebibliography}')[0]
bib=bib.replace('{18}','{34}',1)
new=[
('wang',"Wang, Z., Bovik, A.C., Sheikh, H.R., Simoncelli, E.P.: Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing \\textbf{13}(4), 600--612 (2004)"),
('dncnn',"Zhang, K., Zuo, W., Chen, Y., Meng, D., Zhang, L.: Beyond a Gaussian denoiser: residual learning of deep CNN for image denoising. IEEE Transactions on Image Processing \\textbf{26}(7), 3142--3155 (2017)"),
('romero',"Romero, J., Olson, J.P., Aspuru-Guzik, A.: Quantum autoencoders for efficient compression of quantum data. Quantum Science and Technology \\textbf{2}(4), 045001 (2017)"),
('cong',"Cong, I., Choi, S., Lukin, M.D.: Quantum convolutional neural networks. Nature Physics \\textbf{15}(12), 1273--1278 (2019)"),
('henderson',"Henderson, M., Shakya, S., Pradhan, S., Cook, T.: Quanvolutional neural networks: powering image recognition with quantum circuits. Quantum Machine Intelligence \\textbf{2}(1), 2 (2020)"),
('mari',"Mari, A., Bromley, T.R., Izaac, J., Schuld, M., Killoran, N.: Transfer learning in hybrid classical-quantum neural networks. Quantum \\textbf{4}, 340 (2020)"),
('lloyd',"Lloyd, S., Weedbrook, C.: Quantum generative adversarial learning. Physical Review Letters \\textbf{121}(4), 040502 (2018)"),
('sim',"Sim, S., Johnson, P.D., Aspuru-Guzik, A.: Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms. Advanced Quantum Technologies \\textbf{2}(12), 1900070 (2019)"),
('du',"Du, Y., Hsieh, M.H., Liu, T., Tao, D.: Expressive power of parametrized quantum circuits. Physical Review Research \\textbf{2}(3), 033125 (2020)"),
('cerezo2',"Cerezo, M., Sone, A., Volkoff, T., Cincio, L., Coles, P.J.: Cost function dependent barren plateaus in shallow parametrized quantum circuits. Nature Communications \\textbf{12}, 1791 (2021)"),
('wang2',"Wang, S., et al.: Noise-induced barren plateaus in variational quantum algorithms. Nature Communications \\textbf{12}, 6961 (2021)"),
('kandala',"Kandala, A., et al.: Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets. Nature \\textbf{549}(7671), 242--246 (2017)"),
('schuld2',"Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., Killoran, N.: Evaluating analytic gradients on quantum hardware. Physical Review A \\textbf{99}(3), 032331 (2019)"),
('bergholm',"Bergholm, V., et al.: PennyLane: automatic differentiation of hybrid quantum-classical computations. arXiv preprint arXiv:1811.04968 (2018)"),
('paszke',"Paszke, A., et al.: PyTorch: an imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems. vol. 32, pp. 8024--8035 (2019)"),
('kingma',"Kingma, D.P., Ba, J.: Adam: a method for stochastic optimization. In: International Conference on Learning Representations (2015)"),
]
for k,t in new: bib+="\n\\bibitem{%s}\n%s\n"%(k,t)

out=(front+intro+related+prelim+meth+meth_extra+setup+'\n'+res+perclass+res_extra+comp+disc+tail+
     '\\begin{thebibliography}'+bib+'\\end{thebibliography}\n\n\\end{document}\n')
open('sn/main_sn.tex','w').write(out)
