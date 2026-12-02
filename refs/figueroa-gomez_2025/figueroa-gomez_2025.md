# From Text to Decision: A GenAI Framework for Strategic Evaluation of Funding Opportunities

Yeersainth Figueroa-Gómez<sup>1</sup> · Ixent Galpin<sup>2</sup>

SN Computer Science (2025) 6:828 · <https://doi.org/10.1007/s42979-025-04304-7>

ORIGINAL RESEARCH

Received: 5 August 2025 / Accepted: 12 August 2025  
© The Author(s) 2025  
Published online: 13 September 2025

[Original PDF](figueroa-gomez_2025.pdf)

![SN Computer Science](figs/sn-computer-science-logo.png) ![Check for updates](figs/crossmark-badge.png)

**Correspondence**  
Yeersainth Figueroa-Gómez · <yeersainth.figueroa@uniminuto.edu>  
Ixent Galpin · <ixent@utadeo.edu.co>

<sup>1</sup> Parque Científico de Innovación Social-PCIS, Corporación Universitaria Minuto de Dios, Bogotá, Colombia  
<sup>2</sup> Facultad de Ciencias Naturales e Ingeniería, Universidad de Bogotá-Jorge Tadeo Lozano, Bogotá, Colombia

## Abstract

Organizations seeking external funding often face the labor-intensive challenge of reviewing complex calls for proposals, which typically include legal, financial, and geographic eligibility criteria. This paper presents a hybrid classification approach that integrates generative AI (specifically the GPT-o4-mini model) with semantic embeddings to automate the classification of funding calls as viable or non-viable, and relevant or not, based on both formal criteria and thematic alignment with institutional experience. The model leverages prompt engineering to extract explicit and implicit eligibility information from unstructured call documents and uses sentence embeddings (`all-MiniLM-L6-v2`) to measure semantic similarity between call objectives and a university’s project history. Two prompting strategies are evaluated: a single general prompt and a modular, piecewise prompting approach. The latter, though more computationally intensive, achieves significantly higher performance ($F_1$ score of 0.84 vs. 0.66). This study demonstrates that combining large language models with semantic similarity analysis enhances classification accuracy and supports more informed, efficient decision-making in funding opportunity assessment.

**Keywords** Large language model · Prompt engineering · Semantic embedding · Classification model

## Introduction

Entities seeking to finance projects with external resources regularly face a constant challenge due to the rigorous analysis required to review the eligibility criteria of calls for funding. These calls often include specific requirements related to the legal nature of participating entities, financial indicators, institutional contributions (counterpart funding), and geographical restrictions, which implies a thorough and frequent review of lengthy documents that are also technically complex. For many universities, including the Universidad Minuto de Dios in Colombia, the manual evaluation of these criteria consumes considerable time and human resources, negatively affecting the institution’s ability to respond promptly to funding opportunities.

In the context of this study, a call is considered viable if the institution meets all the criteria required by it. This includes: the type of entity accepted, financial indicators equal to or greater than those required by the call, the type of counterpart contribution requested (i.e., whether it is necessary to provide matching funds in cash or in kind), and geographical restrictions (i.e., the specific locations that the call is willing to fund). Conversely, a non-viable call refers to one in which the institution does not meet one or more of the required criteria, meaning it is not appropriate to submit a project proposal. On the other hand, a call is considered relevant when the institution has experience related to the objective of the call, i.e., the institution has previously implemented projects in similar themes or sectors. A non-relevant call refers to a case where the institution does not have experience aligned with the objective of the call.

This study presents an approach to address this two-faceted classification challenge that employs Large language models (LLMs), i.e., an artificial intelligence (AI) model specialized in understanding and processing natural language (NLP) [1]. Specifically, it uses GPT-o4-mini,[^1] a pre-trained model that is designed to interpret and extract structured information from free text accurately and efficiently. In this case, the model allows for the identification and extraction of both explicit and implicit objectives contained in the calls for funding, as well as the evaluation of specific criteria to classify calls as viable or non-viable according to the conditions of Universidad Minuto de Dios. This classification process is complemented by the use of semantic embeddings, employing the pretrained `all-MiniLM-L6-v2` model from sentence-transformers.[^2] This technique quantifies the similarity between the objectives identified in the analyzed calls and the projects previously executed by Universidad Minuto de Dios, thereby determining whether a call is relevant, providing an additional dimension to the analysis focused on institutional experience.

Our proposal represents a hybrid classification model that takes into account both the classification results produced by the LLM and the semantic similarity measure, thus offering robust and contextualized outcomes. Our evaluation includes: (i) comparisons between prompts used to analyze the calls, (ii) determining similarity thresholds that help identify calls with greater relevance based on institutional experience, and (iii) visualizations of confusion matrices that allow for the evaluation of metrics specific to a classification model. Figure 1 presents the overall architecture of the hybrid model, detailing the data sources, processing steps, modeling components, and resulting outputs.

The structure of this article is as follows. Section “Related Work” presents related work. We employ the widely-established CRISP-DM methodology [2] for this work, and the remainder of the paper broadly follows its phases. The first two phases, business and data understanding, are covered in Section “Business and Data Understanding”. In Section “Data Preparation”, we describe data preparation. Subsequently, in Section “Modeling” we present the modelling phase. Section “Evaluation” desribes the evaluation of the models. The discussion is presented in Section “Discussion”, and finally, conclusions are drawn in Section “Conclusions”.

![Model architecture](figs/figure-1.png)

*Fig. 1 Model architecture*

## Related Work

Work prior to rise to prominence of LLMs employs traditional machine learning models to analyse funding opportunities and grant applications. For example, Freyman et al. [3] evaluates topic co-clustering as a method to automatically classify NSF grant awards, finding it effective for tagging scientific disciplines but less accurate for socioeconomic objectives. Kayal et al. [4] propose FundingFinder, a two-stage ensemble framework that accurately extracts funding organizations and grant information from scientific articles by filtering relevant text and applying sequential learning for named entity recognition.

More recently, the application of NLP and AI to document classification tasks has experienced rapid progress, driven largely by the emergence of LLMs. Models such as GPT-3 and GPT-4 have demonstrated strong capabilities in understanding complex unstructured text and performing classification tasks through prompt engineering and zero-shot learning [1, 5]. These capabilities have been particularly useful in domains where traditional rule-based systems (e.g., TAXMAN [6]) fail to generalize across diverse document formats and terminologies. As such, LLMs have been used in legal text analysis, contract review, and compliance monitoring, where extracting implicit meaning and conditional logic is essential.

Recent studies have explored the application of LLM fine-tuning techniques for clause-level legal document classification. For example, Rietvelt [7] explores the use of BERT to automate the extraction of eligibility criteria from funding opportunity data, aiming to replace Elsevier’s current manual process. A three-step BERT-based classification approach was tested and outperformed BiLSTM [8] and traditional machine learning models. LegalPro-BERT identifyies specific contractual provisions by adapting BERT to legal taxonomies [9]. Wijayakoon et al. [10] have benchmarked GPT-based systems versus human lawyers, finding that GPT models can match or exceed lawyer accuracy in identifying legal risks and clause relevance, while operating significantly faster and more cost-effectively.

While previous studies have demonstrated the potential of machine learning and LLMs for tasks such as tagging research grants by topic [3], extracting funding references from publications [4], or automating eligibility detection using BERT [7], these approaches typically focus on metadata extraction, publication analysis, or general grant tagging. In contrast, our work addresses the specific institutional challenge of classifying funding calls as viable or non-viable, and relevant or not relevant, based on both formal eligibility criteria and thematic relevance to an organization’s project history. By combining GPT-based prompt engineering with semantic similarity scoring using sentence embeddings, we propose a hybrid classification approach that not only extracts and interprets complex unstructured text but also aligns it with historical institutional experience, an aspect largely unexplored in existing literature.

## Business and Data Understanding

The Universidad Minuto de Dios considers the acquisition of external funding to be a strategic institutional action. To achieve this, it is necessary to carry out processes of searching for and analyzing funding sources that support research projects, social development initiatives, or consulting services. Funding opportunities can come from various sources. Among the most common are international cooperation funds, public and private entities, and multilateral organizations [11]. Currently, the process of analyzing a funding opportunity or call requires specialized technical personnel in project management with knowledge of legal concepts to determine whether the call is viable or not, with the aim of submitting a project for funding.

A large number of calls are published daily from various sources, making it time-consuming and cumbersome for the institution to efficiently analyze most of the calls that could be viable and relevant for the submission of projects developed by Universidad Minuto de Dios. This is due to many calls having lengthy terms of reference that are time-consuming to review, and in other cases, difficult to understand, which requires significant time from specialized personnel.

Furthermore, classification errors can occur in this process. The most critical case arises when a call is classified as non-viable and non-relevant based on certain validation criteria, when it is indeed a viable and relevant opportunity to obtain funding. This would represent a missed opportunity to obtain funding; in this context, such a validation error is referred to as a false negative within a classification model. Another common case is classifying a call that is not viable or relevant, based on its terms of reference, as one that is viable and relevant. In the context of a classification model, this would represent a false positive. While this type of classification error resulted in wasted time by personnel, it is an error that can be corrected by applying more rigorous validation criteria to the call.

![Project experience by funder type](figs/figure-2.png)

*Fig. 2 Project experience by funder type*

![Project experience by thematic line](figs/figure-3.png)

*Fig. 3 Project experience by thematic line*

For the development of this study, two types of data sources were used: (i) A relational data source owned by the university, which compiles information on the experience of projects carried out with various external funders. This dataset contains 131 records and 5 attributes, collected from 2013 to 2025, and refers to the university’s experience with externally funded projects. Each record related to a project that the university has undertaken. The attributes for each record are: `project_name`, `project_objective`, `thematic_line`, `funder_class` and funder. The categories available for `thematic_line` are Income generation for communities, Management of STI (Science, Technology, and Innovation), Promotion of social innovation, Engineering for community development and STEM education. The categories for `funder_class` are Public, Private, International cooperation, Foundation, Mixed, and Donation; (ii) An unstructured data source consisting of 100 PDFs of calls for proposals, organized into two subfolders: one containing 50 viable calls and the other containing 50 non-viable calls. During the data exploration process, both types of sources were reviewed. In the case of the structured database containing the university’s project experience, various attributes were examined. Figure 2 presents project experience according to funder type. Figure 3 shows project experiences according to the thematic line, allowing us to understand which topics the institution has the greatest capacities in. In the case of the unstructured data source, Figure 4 shows the number of PDFs related to calls labeled as viable and non-viable. Figure 5 presents the number of characters per PDF, where a higher character count is observed in non-viable calls. This is because many of these documents correspond to public tenders, which are typically longer due to the detailed nature of their terms of reference. This type of non-viable calls was intentionally included in order to test the model with more detailed and extensive documents.

![PDF distribution: viable vs. not viable](figs/figure-4.jpeg)

*Fig. 4 PDF distribution: viable vs. not viable*

![Total characters in PDFs by class](figs/figure-5.jpeg)

*Fig. 5 Total characters in PDFs by class*

## Data Preparation

During the data preparation phase, key aspects were considered, including text extraction, tokenization adjustments to ensure proper functioning of the OpenAI API, and the selection of pretrained embeddings to guarantee the quality and relevance of the model. The main stages and technical justifications are described below:

- **Cleaning and standardizing tabular data:** The project experience data was processed using the Pandas library, with empty rows removed and column names standardized. This cleaning ensures that historical project information can be used for later similarity analysis and visualization [12].

- **Text extraction from PDFs:** The PyPDF2 library was used due to its ability to read structured PDF files while preserving the order of textual content. This step enables the transformation of calls for proposals into manipulable plain text [13].

- **Tokenization and truncation with `tiktoken` :** Before sending text to models such as GPT-o4-mini via its API, it must be segmented into units compatible with the model’s maximum token limit. `tiktoken` allows efficient and accurate token counting, which is crucial for selecting representative text fragments without exceeding the model’s input constraints [14].

- **`ThreadPoolExecutor` :** Given the volume of documents, this Python module allows for parallelization of independent tasks (such as processing multiple PDF files), which typically involve wait times [15].

- **Advanced prompting:** Both practical and advanced prompt structures were developed to achieve more accurate and controlled responses from language models such as GPT-4 [5].

- **Embedding selection:** The pretrained model `all-MiniLM-L6-v2` was selected for semantic embeddings due to its balance between speed, accuracy, and its ability to capture semantic relationships between phrases and paragraphs. This numerical representation of text enables the evaluation of similarity between the objectives of funding calls and the areas of expertise within the institution [16].

## Modeling

Recall that as a part of the data modeling process, the capabilities of LLMs and semantic embeddings are employed to comprehensively assess institutional viability in relation to funding calls. To extract objectives and validate criteria that determine whether a call is viable or not, various prompt templates are devised, which are instantiated and sent to OpenAI’s GPT-o4-mini model. This model is selected for its ability to understand complex natural language, identify both explicit and implicit criteria within texts, and its lower usage cost compared to other models available on the OpenAI platform. Its use enables inferences that go beyond surface-level keyword analysis. Table 1 presents a summary of the prompts used to assess the viability of calls based on the criteria defined by Universidad Minuto de Dios. Following an experimental evaluation reported ahead, in Section “Evaluation”, it is determined that prompts with more specific purpose are more effective than a general prompt that aims to perform all the analysis together. For this reason, various prompts are used to extract the analysis criteria.

An example of the Prompt 1 template used to extract the general and specific objective from calls follows:

**Table 1** Prompts employed for call analysis

$$
\scriptsize
\begin{array}{lll}
\hline
\textbf{Prompt}&\textbf{Purpose of the prompt}&\textbf{Analysis criteria}\\[0pt]
\hline
\textit{Prompt 1}&\text{Extract general and specific}&\text{Obtain call objectives to later compare}\\[0pt]
&\text{objectives from calls}&\text{their similarity with institutional experience}\\[3pt]
\textit{Prompt 2}&\text{Assess and determine whether a call}&\text{Type of entity: Calls that accept}\\[0pt]
&\text{is viable or not for the university}&\text{participation from private universities}\\[0pt]
&&\text{Counterpart funding: Calls that do not require}\\[0pt]
&&\text{financial contributions, only in-kind contributions}\\[0pt]
&&\text{Geographic location: Calls that allow project}\\[0pt]
&&\text{submissions from Colombia}\\[3pt]
\textit{Prompt 3}&\text{Assess and determine whether a call}&\text{Financial indicators: Calls that require indicators}\\[0pt]
&\text{is viable or not for the university}&\text{equal to or below those reported by the university}\\[0pt]
\hline
\end{array}
$$


```text
You must:
- Search the entire content, even without explicit headings.
- Infer the objectives if they are implicit in the language.
- Do not invent anything: respond only with what can be reasonably deduced.
- If there is insufficient information, respond exactly: *"No specific
objectives found."*
Expected format:
General Objective:
- ...

Specific Objectives:
- ...

Text:
<<terms_of_reference>>
```

The prompt template is instantiated by replacing `<<terms_of_reference>>` with the text extracted for a particular PDF containing the particular call for funding being analyzed. Similar prompt templates are employed for extracting the type of entity the call is aimed at, whether counterpart funding may be in-kind, the geographic location, and financial indicators, as mentioned in Table 1.

For determining call relevance, semantic similarity is calculated using an embedding technique that transforms texts into meaningful vectors. This is implemented using the Python library sentence-transformers [16]. Cosine similarity is then computed, which measures the angle between two vectors in a high-dimensional space, where the focus is not on text length but on semantic direction [17]. Similarity is calculated between the objectives described in each funding call and the objectives of projects historically carried out. Figure 6 presents the results of the semantic similarity threshold sensitivity analysis, with the aim of identifying the most suitable threshold for this process.

To visualize the similarity between the analyzed calls and the institution’s experience, a non-linear dimensionality reduction technique, t-SNE (t-distributed Stochastic Neighbor Embedding), was applied. This method is primarily used for visualizing high-dimensional data in 2D [18]. t-SNE enables the visualization of calls labeled as viable and non-viable to identify how close they are to the set of projects representing the institution’s past experience. Figure 7 illustrates the similarity of the calls in relation to institutional experience, using a similarity threshold of 0.62. This threshold was selected as it represents a high level of semantic similarity, given that 75% of all calls had a similarity score greater than or equal to this value. The figure reveals several interesting clusters. One notable cluster consists of a concentration of viable calls located near historical projects, indicating that many viable calls share strong similarities with the institution’s previous work. Another cluster includes non-viable calls that are also close to past projects; in these cases, although the content is similar, another criterion (e.g., the type of eligible entity or geographic location) renders the call non-viable.

Based on the above, this process can be construed as a hybrid binary classification model, where a dual classification logic is implemented. It combines both GPT-based textual classification and semantic similarity analysis. In this way, a call is deemed to be viable and relevant if the GPT classification determines if it is viable, and the distance between the text of the call, and the `project_objective` text in the historical database $\le 0.62$. This rule ensures that not only formal eligibility criteria are evaluated, but also thematic relevance and institutional experience are considered as key factors in selecting viable and relevant calls.

![Comparison of similarity thresholds for calls](figs/figure-6.png)

*Fig. 6 Comparison of similarity thresholds for calls*

![T-SNE: calls vs. project experience](figs/figure-7.jpeg)

*Fig. 7 T-SNE: calls vs. project experience (Similarity $\ge 0.62$)*

## Evaluation

The results of this study employ the evaluation of specific metrics for a classification model, namely precision, recall, and $F_1$ score. In addition, part of the results include the application of prompt engineering, aimed at analyzing the model’s behavior based on adjustments made to the prompts used in evaluating the calls according to the defined criteria. In this section, the evaluation includes two types of prompting approaches, viz.,

**Prompting approach 1:** A single, “all-in-one” prompt is employed. In this case, a general prompt is implemented that analyses all criteria described in Table 1 to be evaluated for the calls.

**Prompting approach 2:** A piecewise series of specialized prompts is employed, in a modular fashion. In this case, the process is divided into three prompts: objective extraction, financial evaluation, and general evaluation, as described in Table 1.

![Confusion matrices obtained evaluating Prompting Approach 1](figs/figure-8.png)

*Fig. 8 Confusion matrices obtained evaluating Prompting Approach 1*

![Confusion matrices obtained evaluating Prompting Approach 2](figs/figure-9.png)

*Fig. 9 Confusion matrices obtained evaluating Prompting Approach 2*

Figure 8 presents resulting confusion matrix and associated metric from evaluating Prompting Approach 1. Figure 8a presents the classification results based solely on GPT prompts under the general, “all-in-one” prompt. The second confusion matrix, shown in in Figure 8b , presents the classification results using GPT prompts combined with semantic similarity between the objectives of the calls and the institutional experience, for calls that are both viable and relevant. For the latter case, an improvement in classification scores is observed.

Figure 9 shows the results obtained using Prompting Approach 2. This includes a confusion matrix displaying the results generated solely from GPT prompts using the piecewise prompt structure (Fig. 9a), and a second confusion matrix showing the classification results combining GPT outputs with the similarity between the objectives of the calls and the institutional experience (Fig. 9b). In this case, taking relevance into account leads to a slight decrease in model performance, although it is noted that classifying both viability and relevance constitutes a harder problem than just classifying a single characteristic.

Table 2 provides a summary of the results obtained for both prompting approaches. It is observed that Prompting Approach 2, in which call information is analyzed using separate, piecewise, yields superior performance, albeit at an increased cost in terms of token consumption.

**Table 2** Evaluation results by prompting approach for classifying $\text{viable} \cap \text{relevant}$

$$
\scriptsize
\begin{array}{lllll}
\hline
\textbf{Approach}&\textbf{Token consumption}&\textbf{Accuracy}&\textbf{Recall}&\boldsymbol{F_1}\ \textbf{Score}\\[0pt]
&&&\textbf{(macro avg)}&\textbf{(macro avg)}\\[0pt]
\hline
1&\text{4000 tokens consumed for extraction}&0.66&0.66&0.66\\[0pt]
2&\text{7000 tokens consumed per prompt}&0.84&0.84&0.84\\[0pt]
&\text{(21,000 in total)}&&&\\[0pt]
\hline
\end{array}
$$


## Discussion

Based on the two evaluations conducted, significant variations can be observed in the performance of the model that classifies calls as viable or non-viable, especially when complemented by the semantic similarity between the objectives of the calls and the institution’s past experience.

In this case, for the first evaluation, where a simplified prompt structure was applied, the model achieved a precision rate of 66%. This performance is directly related to the characteristics of the prompt, particularly the 4,000-token limit for text extraction, the use of generic instructions whose interpretation relies heavily on the model, and the overall structure, which is defined by a single function. In this evaluation, the relevance of the model lies in the true negative results, as they reflect the model’s ability to correctly identify viable calls. Although the model generally succeeds in classifying viable calls, it still exhibits classification errors.

A notable improvement in the model’s performance was observed in the second evaluation, where the model achieved a precision rate of 84%. This enhancement is primarily attributed to the use of a more detailed and advanced prompting strategy, which implemented modular functions to more accurately assess the defined criteria. An additional factor was the increase in the token limit for text extraction to 7,000 tokens, which allowed for more comprehensive input, processed through modular functions. Furthermore, the instructions and interpretations were framed with explicit conditions, significantly enhancing the model’s accuracy. As a result, this version of the model yielded better classification outcomes for both true negatives and true positives, indicating an overall improvement in performance.

In summary, the application of different prompt structures revealed varying performance levels in the classification model, highlighting the importance of prompt engineering through the use of diverse strategies. Additionally, this study underscores the value of combining LLMs with complementary approaches, such as the use of semantic embeddings, to enhance the accuracy of classification models. This hybrid approach contributes to the simplification of critical tasks for the Universidad Minuto de Dios, enabling more efficient and informed decision-making in the evaluation of funding opportunities.

Future extensions of this work could include a systematic evaluation of prompt sensitivity to explore how variations in wording or structure influence performance. It would also be valuable to investigate the impact of token truncation strategies on accuracy for longer calls, ensuring that key information is preserved. In addition, a formal error propagation analysis could help identify which stages of the pipeline offer the greatest opportunity for improving the final viability and relevance classifications. While this initial study focuses on 100 funding calls and 131 past project records from a single institution, this scope allowed us to work with well-curated, high-quality data and establish a proof-of-concept. Future research will extend the dataset to include larger volumes of calls and project histories from multiple institutions and external sources, enabling cross-institutional evaluation and reducing the risk of overfitting. Such expansion will provide a stronger basis for assessing the generalizability and robustness of the proposed approach.

## Conclusions

Overall, this study proposes a hybrid architecture aimed at classifying funding calls as viable or non-viable by integrating LLMs with semantic analysis techniques. The findings highlight the importance of adapting token limits to ensure uninterrupted model performance, as well as the need to incorporate efficient alternatives, such as parallel request execution, to reduce processing time and improve scalability.

The results demonstrate that combining LLMs with semantic similarity measures significantly enhances the accuracy of the model compared to systems based solely on rule-based logic or direct classification. This fusion of approaches enables the evaluation of both formal eligibility criteria and the thematic alignment with institutional experience, offering a more comprehensive and robust decision-making framework.

From an operational standpoint, this model represents a potential solution that reduces analysis time and generates strategic information, thereby facilitating institutional decision-making. Moreover, the integration of interactive visualizations based on t-SNE and similarity thresholds enables an intuitive understanding of the semantic space of the calls for proposals, which is particularly valuable for interdisciplinary teams.

Finally, this model serves as a key input for future studies, where it is recommended to explore the performance of alternative LLMs and to conduct a cost analysis for real-world deployment and production. Such evaluation would determine the model’s viability as a scalable and adaptable solution for any institution, ultimately positioning it as a generative AI–based tool for administrative and strategic decision-making contexts.

**Author Contributions** Yeersainth Figueroa-Gómez contributed with conceptualization, methodology, coding, evaluation and paper writing. Ixent Galpin contributed with conceptualization, paper writing and supervision.

**Funding** Open Access funding provided by Colombia Consortium.

**Data Availability** The datasets used and analyzed during the current study are not publicly available due to institutional policies and confidentiality agreements. Specifically, the structured dataset containing project experience is proprietary to Universidad Minuto de Dios and includes sensitive information related to external funding projects. The unstructured dataset consists of calls for proposals sourced from various funding organizations, which may include copyrighted content. However, anonymized or synthetic samples of the data and the code used for processing and modeling can be made available by the corresponding author upon reasonable request.

### Declarations

**Conflict of Interest** The authors declare that they have no conflict of interest.

**Research Involving Human and/or Animals** This article does not contain any studies with human or animal participants.

**Informed Consent** There are no human participants in this article and informed consent is not applicable.

Open Access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit <http://creativecommons.org/licenses/by/4.0/>.

## References

1. Chang Y, Wang X, Wang J, Wu Y, Yang L, Zhu K, Chen H, Yi X, Wang C, Wang Y, et al. A survey on evaluation of large language models. ACM Trans Intell Syst Technol. 2024;15(3):1–45.

2. Wirth R, Hipp J. Crisp-dm: towards a standard process model for data mining. In: Proceedings of the 4th International Conference on the practical applications of knowledge discovery and data mining. vol. 1, pp. 29–39. Manchester, 2000.

3. Freyman CA, Byrnes JJ, Alexander J. Machine-learning-based classification of research grant award records. Res Eval. 2016;25(4):442–50.

4. Kayal S, Afzal Z, Tsatsaronis G, Doornenbal M, Katrenko S, Gregory M. A framework to automatically extract funding information from text. In: Machine learning, optimization, and data science: 4th International Conference, LOD 2018, Volterra, Italy, September 13-16, 2018, Revised Selected Papers 4. pp. 317–328. Springer 2019.

5. Wei J, Wang X, Schuurmans D, Bosma M, Xia F, Chi E, Le QV, Zhou D, et al. Chain-of-thought prompting elicits reasoning in large language models. Adv Neural Inf Process Syst. 2022;35:24824–37.

6. McCarty LT. Reflections on taxman: an experiment in artificial intelligence and legal reasoning. In: Scientific models of legal reasoning. Routledge; 2013, pp. 145–202.

7. Rietvelt D. Extracting information from funding opportunities using state-of-the-art NLP method BERT with minimized data annotation. Master’s thesis, University of Twente 2022.

8. Siami-Namini S, Tavakoli N, Namin AS. The performance of lstm and bilstm in forecasting time series. In: 2019 IEEE International conference on big data (Big Data). pp 3285–3292. IEEE 2019.

9. Tewari A. Legalpro-bert: Classification of legal provisions by fine-tuning bert large language model 2024. arXiv preprint arXiv:[2404.10097](http://arxiv.org/abs/2404.10097)

10. Wijayakoon C, Dong H, Bandara H, Tari Z, Soin A. Legal compliance evaluation of smart contracts generated by large language models. 2025. arXiv preprint arXiv:[2506.00943](http://arxiv.org/abs/2506.00943).

11. Agencia Presidencial de Cooperación Internacional de Colombia (APC-Colombia): Análisis de cooperación internacional no reembolsable 2023. Technical report, APC-Colombia, Bogotá, Colombia. 2024 <https://www.apccolombia.gov.co/sites/default/files/2024-12/D_WEB_Informe%20AOD.pdf>. Accessed 26 Aug 2025.

12. The pandas development team: pandas: Python data analysis library. 2025. <https://pandas.pydata.org/>. Accessed 15 Jun 2025.

13. PyPDF2 Contributors: Pypdf2: A pdf toolkit. 2025. <https://github.com/py-pdf/PyPDF2>. Accessed 15 June 2025.

14. OpenAI: `tiktoken`: Tokenizer for openai models. 2023. <https://github.com/openai/tiktoken>. Accessed 15 June 2025.

15. Python Software Foundation: concurrent.futures — launching parallel tasks. 2024. <https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ThreadPoolExecutor>. Accessed 15 June 2025.

16. Reimers N, Gurevych I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In: Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP). pp. 3982–3992. Association for Computational Linguistics 2019. <https://doi.org/10.18653/v1/D19-1410>.

17. Salton G, Wong A, Yang CS. A vector space model for automatic indexing. Commun ACM. 1975;18(11):613–20. <https://doi.org/10.1145/361219.361220>.

18. van der Maaten L, Hinton G. Visualizing data using t-sne. J Mach Learn Res. 2008; 9(Nov):2579–2605. <http://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf>. Accessed: 26 Aug 2025.

**Publisher's Note** Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

[^1]: <https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/>.

[^2]: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>.
