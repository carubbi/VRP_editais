# Generative AI for Data Scraping

[Original PDF](cohen_2026.pdf)

**Maxime C. Cohen**  
Desautels Faculty of Management, McGill University, maxime.cohen@mcgill.ca

**Eddy Hage-Youssef**  
School of Computer Science, McGill University, eddy.hage-youssef@mail.mcgill.ca

Web scraping has become a widely adopted tool for acquiring real-time market intelligence, with applications spanning competitive monitoring, demand forecasting, and financial analysis. This paper evaluates how large language models (LLMs) can be leveraged to perform web data extraction through three approaches: AI-assisted code generation, direct HTML extraction, and vision-based analysis. We first review each method along with its benefits and limitations, and situate them within a two-layer pipeline that comprises a retrieval layer (accessing page content) and an extraction layer (parsing target fields). We then conduct an empirical evaluation of 6,000 web pages from six domains (amazon.com, cars.com, upwork.com, reuters.com, wikipedia.org, and finance.yahoo.com), comparing these AI-powered extraction methods to traditional scraping techniques and to a naive AI approach based on direct LLM web search capabilities. We also present a four-level retrieval escalation ladder in which an LLM generates the retrieval code at each level, automatically escalating across infrastructure tiers until retrieval succeeds. Our results show that AI-powered methods achieve 97.2–100% accuracy across all six domains, with per-page costs as low as \$0.00018. However, a careful stability test with 18,000 extraction attempts reveals that the most user-friendly approach (the naive AI approach) suffers from reliability issues, making it unsuitable for production use. These findings suggest that AI-powered methods meaningfully lower the technical barrier to web scraping while maintaining near-perfect extraction accuracy. Thus, they represent a substantial improvement over traditional approaches for users with moderate technical expertise. Nevertheless, full democratization remains limited due to the unreliability of the naive AI method. We ultimately provide guidance on method selection for different user profiles and operational contexts. Finally, we provide an open-access platform with step-by-step tutorials to implement each AI-powered data scraping method at <https://genai-for-data-scraping.onrender.com>. Code and data are available at <https://github.com/genai-data-scraping/genai-data-scraping/tree/review>.

*Key words*: Generative AI, Large language models, Data scraping, Business analytics

## 1. Introduction

Web data extraction has become an increasingly important capability for organizations seeking to acquire timely market intelligence (McGuire et al. 2012). While traditional web scraping methods have long served this need, recent advances in generative AI (GenAI) and large language models (LLMs) have introduced new approaches to data extraction that reduce the technical expertise required and offer greater adaptability to changing website structures.

The world is generating digital information at an unprecedented scale. According to Seagate Technology, the International Data Corporation projected that the global datasphere would reach 163 zettabytes by 2025, representing a ten-fold increase from 2016 (Seagate Technology 2017). Much of this data resides on the open web, and many companies have responded by turning to web scraping to collect market intelligence. According to Oxylabs, as reported by Yahoo Finance, web scraping is now one of the most valuable sources of alternative data for e-commerce businesses, with more than 82% of e-commerce retailers reporting its use for external data collection (Yahoo Finance 2024). As shown in Figure 1, the web scraping software market exceeded \$1 billion in 2024 and is projected to reach \$2.49 billion by 2032, reflecting how critical this practice has become across many industries (Apify 2024).

![Figure 1](figs/figure-1.png)

**Figure 1** Predicted web scraping software market size by year (source: ScrapeOps 2025, permission obtained).

Web scraping supports a range of analytical and operational use cases. For example, businesses can use scraped data to train machine learning models for demand prediction and inventory optimization. Data-driven forecasting has been estimated to reduce supply chain errors by 20–50% and decrease product unavailability by up to 65% (McKinsey & Company 2022). Web-scraped data can also be used to fine-tune domain-specific LLMs. Market research and competitive intelligence are another application, where companies monitor competitors’ prices, promotions, special offers, inventory availability, and marketing strategies to maintain a competitive advantage. Financial institutions and investment firms can use data obtained via web scraping to inform trading strategies and risk assessments.

Web data is also a primary input to empirical and industrial research across operations, analytics, economics, marketing, and management. Pricing and assortment data scraped from e-commerce and marketplace websites often underpin empirical work in revenue management, dynamic pricing, and retail operations; listing and review data support research on online marketplaces, platform design, and consumer choice; labor-market data inform studies on gig-economy operations and labor economics.

The adoption of GenAI across most business functions has grown substantially in recent years. According to a McKinsey report, organizations that regularly use GenAI in at least one business function increased from 33% to 71% between 2023 and 2024 (McKinsey & Company 2024). Reported efficiency gains in functions such as customer service, marketing, and software engineering range from 30% to 50% (Boston Consulting Group 2023).

Web scraping is one area where LLM-based tools have seen rapid adoption, with several commercial and open-source solutions emerging in recent years. This paper contributes to this area by describing several AI-powered scraping methods, discussing their advantages and limitations, and presenting a rigorous empirical comparison of the different methods across six domains. The retrieval escalation ladder (Section 4) targets publicly accessible, unauthenticated pages whose target data appears in the rendered HTML or visual representation. The extraction-layer methods (Methods 1–3), however, operate on already-retrieved content regardless of origin.

To present this analysis, we find it useful to decompose the web scraping process into two conceptually distinct layers. First, the *retrieval layer* is concerned with accessing the target page and obtaining its content in a processable form, which entails handling JavaScript rendering and anti-scraping defenses; it is primarily an infrastructure problem. Second, the *extraction layer* is concerned with parsing the retrieved content to isolate the target data fields; it can be seen as an interpretation problem. Prior work on LLM-based scraping has focused mainly on the extraction layer. In this paper we examine both: our three AI-powered methods address the extraction layer, and we additionally demonstrate how an LLM can assist at the retrieval layer by generating retrieval code across a sequence of infrastructure tiers.

## 2. Related Work

Web scraping has a long history in both industry and academia, with early systems relying on rule-based wrappers and site-specific extraction patterns that were effective but brittle to layout changes (Hao et al. 2011, Lockard et al. 2019). A bibliometric analysis by Barba et al. (2025) documents how interest in combining web scraping with AI-based models has grown substantially since 2017, though rigorous empirical comparisons of competing approaches remain scarce.

The closest antecedent to our work is Arora et al. (2023), who evaluate two LLM-based extraction strategies on heterogeneous data lakes: direct extraction and code generation. The authors find that code generation is cheaper but may be less accurate. Our study extends this comparison on live web pages across six different domains, adds vision-based extraction and a naive AI baseline, and considers important metrics such as cost, latency, and reliability. Relatedly, Pushpalatha and Aravindan (2025) compare three LLM-based scraping approaches on a single academic-event extraction task. Ahluwalia and Wani (2024) propose a RAG-based[^1] extraction architecture and analyze it across three sub-tasks, whereas our study compares five scraping approaches across six domains against human-verified ground truth.

Xu et al. (2023) provide a survey of LLM-based information extraction approaches, showcasing that zero-shot prompting is competitive with supervised baselines across a range of tasks, which motivates our choice to consider off-the-shelf LLMs without fine-tuning. Within the web scraping literature specifically, Bhardwaj et al. (2026) benchmark LLM scraping workflows across 35 websites and five security tiers, focusing on accessibility and security implications rather than extraction accuracy, cost, or reliability. Finally, Brach et al. (2026) introduce a large-scale dataset of real-world LLM extraction events, but measure syntactic JSON compliance rather than semantic correctness against human-verified ground truth.

Our paper makes four contributions that collectively distinguish it from this body of work: (1) a large-scale empirical benchmark of five scraping approaches across 6,000 manually verified pages from six structurally diverse domains; (2) a stability analysis of the naive AI method comprising 18,000 independent extraction attempts, documenting accuracy that ranges from 0% to 100% for the same URLs under identical conditions; (3) a two-layer pipeline framing and an LLM-guided retrieval-layer demonstration that identifies where LLM-assisted methods add value and where infrastructure becomes the binding constraint; and (4) a practitioner decision framework for method selection together with an open-access tutorial platform at <https://genai-for-data-scraping.onrender.com> that makes these methods accessible for a broad, non-specialist audience.

## 3. Traditional Web Scraping Approaches

Organizations traditionally used programming tools and scripts to scrape data from websites. At a high level, these scripts fetch a web page’s content and extract the relevant information specified by the user. The practical significance of web scraping is illustrated by several well-documented cases. For instance, Google founders, Larry Page and Sergey Brin, built their initial search index by systematically crawling the web and extracting structured data from millions of pages, including full HTML content, link structures, and text formatting details, as part of their “BackRub” research project while they were doctoral students at Stanford University (Brin and Page 1998). Similarly, Airbnb launched its home rental marketplace by developing automated web scraping tools to extract regional data from Craigslist and enable cross-posting of listings, requiring them to “visit every Craigslist and scrape the names and codes for every region” to populate their integration system (GrowthHackers 2023).

Depending on the target website’s architecture and complexity, engineers must choose from various technical approaches, as we discuss next.

### 3.1. HTTP Requests + HTML Parsing

For static websites, it is common to rely on a two-step process to extract and scrape data. First, HTTP client libraries like the Requests library in Python[^2] automatically visit web pages and download their HTML content. Second, HTML parsing tools like the Beautiful Soup library[^3] read through this code to find and extract specific information using identifiers such as tags, CSS selectors, and XPath expressions.[^4] This approach works well for websites where all the content loads immediately and does not require JavaScript or user interactions.

### 3.2. Headless Browsers for Dynamic Content

Many modern websites rely on JavaScript to render content dynamically rather than serving it directly in the initial HTML. In these cases, scrapers often use browser automation tools such as Selenium[^5] or Playwright.[^6] These tools control browser instances programmatically, execute JavaScript code, and simulate user interactions such as clicking buttons.

### 3.3. Crawling Frameworks

Large-scale projects require frameworks like Scrapy,[^7] which automate multi-page crawling through defined “spiders” that systematically visit URLs and extract data. These spiders start with seed URLs and automatically follow links to discover additional pages to scrape.

These traditional approaches have powered web data extraction for decades and come with both advantages and drawbacks.

### 3.4. Benefits

**Precision and control:** Traditional custom-coded scrapers can be tuned to precisely extract the required data fields and allow developers to maintain complete control over the data pipeline. The extraction logic can be tailored to the requirements of each use case, and when correctly implemented, yields high accuracy and completeness.

**Cost efficiency:** Traditional scrapers avoid recurring per-query API fees, making them cost-effective for high-volume extraction once the initial development investment is made.[^8]

### 3.5. Limitations

**Website and page specificity:** Traditional web scrapers are typically tailored to specific websites. For example, a scraper designed for Amazon product pages will not work on eBay or Walmart without substantial modifications, as each site has its own unique HTML structure and CSS conventions. Even within a single website, different page types, such as product listings versus search results, often require distinct parsing logic, further complicating scraper development and maintenance.

**Need for technical expertise:** Developing and managing web scrapers requires both programming expertise and a good understanding of web technologies. Engineers must know how to navigate and extract content from HTML structures using tools like CSS selectors, XPath, and other parsing techniques. As a result, traditional web scraping has largely been limited to technically skilled users.

**High maintenance effort:** Web scrapers are inherently fragile and prone to breaking when websites undergo structural or layout changes. For instance, if `<div>` elements are rearranged or CSS class names are modified, the scraper’s parsing logic may fail. As a result, developers must continuously monitor and update their code to keep pace with these changes. This ongoing maintenance can represent a substantial and recurring burden for organizations.

**Reliance on structural markers:** Traditional scrapers are effective at extracting structured information, such as a price or product name, from predictable HTML tags. However, they depend on stable, explicitly marked HTML structures. When page layouts change or content is rendered dynamically, the extraction logic may fail, requiring manual intervention to restore functionality.

## 4. Retrieval Layer: LLM-Guided Escalation

A central question motivating this section is whether LLMs can meaningfully contribute to the retrieval layer, given that anti-scraping defenses are an infrastructure challenge that language models cannot easily overcome. We argue that LLMs contribute at the retrieval layer not by defeating defenses, but by eliminating the engineering overhead of writing and maintaining retrieval code. In a conventional scraping pipeline, engineers typically need to manually write separate retrieval scripts for each target domain and each infrastructure configuration (e.g., plain HTTP for simple sites, Selenium for JavaScript-rendered content, managed proxies for protected sites). This per-domain, per-configuration manual effort is precisely the kind of repetitive coding task that LLMs typically handle well. With this in mind, we design a four-level escalation ladder in which an LLM generates the retrieval code at each level from a natural language description of the level’s requirements and the target URL. If retrieval fails at a given level (where a failure is defined as not correctly returning the page’s primary content structure), the pipeline automatically escalates to the next level. Additionally, no hand-coded, domain-specific logic is used at any level. Instead, the LLM produces environment-specific retrieval scripts for any URL and any infrastructure back-end without manual intervention, hence reducing the engineering burden of assembling a complete scraping pipeline regardless of the target site’s complexity. Throughout the escalation ladder, retrieval code was generated using Claude Sonnet 4.6.

### 4.1. Level 1: Plain HTTP Requests

The first level uses a standard HTTP client to fetch a page’s HTML directly, implemented via the Python `requests` library. This approach is effective for static websites that serve their primary content in the initial HTML response and do not deploy bot detection. It incurs a negligible computational cost and introduces no additional infrastructure dependencies. The LLM generates a minimal retrieval script given the target URL and a specification of the desired output format.

### 4.2. Level 2: Requests with Realistic Browser Headers

The second level augments the plain HTTP request with a realistic browser header profile, including a Chrome User-Agent string, Accept-Language, Accept-Encoding, and Referer fields consistent with an organic browser session. Many websites filter automated requests at the network level by inspecting these headers, and the absence of a realistic profile is sufficient to trigger a block or return a degraded response. The LLM generates the complete header configuration from a natural language description of the target browser environment, without requiring the practitioner to know which specific header fields are inspected by the target site or what values are considered legitimate.

### 4.3. Level 3: Playwright Headless Browser with Stealth Mode

The third level uses Playwright, a headless browser automation framework, configured with stealth mode plugins that suppress standard browser fingerprinting signals. Fingerprinting-based detection[^9] works by identifying anomalies in the browser environment (e.g., missing plugins, inconsistent screen properties, non-human timing patterns) that distinguish automated sessions from organic user traffic. Stealth mode addresses these signals by patching the browser’s JavaScript environment to present a consistent, human-like profile. This level additionally handles websites that rely on JavaScript to render their primary content, as Playwright executes the full page JavaScript before returning the Document Object Model (DOM).[^10] The LLM generates the Playwright script from a description of the page interaction required, including wait conditions for dynamic content and any necessary scroll or click interactions to expose the target data.

### 4.4. Level 4: Managed Proxy Service with Full JavaScript Rendering

The fourth level routes requests through a managed proxy service (ScrapingBee) that provides premium residential proxy rotation, CAPTCHA solving,[^11] and full JavaScript rendering. Residential proxies route traffic through IP addresses associated with genuine consumer devices, making requests substantially harder to distinguish from organic user traffic at the network level. This level is designed for websites that deploy commercial bot-management services such as Cloudflare and DataDome, advanced behavioral fingerprinting, and IP rate limiting. In our retrieval demonstration (Table 1), the cars.com listing served a Cloudflare challenge to the Level-3 headless browser and was retrievable only after escalation to this level. The LLM generates the ScrapingBee API call and configuration parameters from a natural language description of the retrieval requirements, including JavaScript rendering settings and proxy geolocation preferences where relevant. It is important to note that the retrieval success at this level is enabled by the infrastructure capability of the managed proxy network, and not by LLM reasoning. The LLM’s contribution remains that of a code generator: it eliminates the need to manually write and maintain separate API integration scripts for each domain, but the underlying anti-detection capability is provided by the proxy infrastructure.

### 4.5. Scope and Limitations of the Retrieval Layer

The escalation ladder covers the range of retrieval challenges encountered across five representative domains in our retrieval demonstration (we excluded upwork.com, whose freelancer profiles are served only to authenticated sessions). It does not claim to handle all websites. Platforms that require user authentication, such as professional networking sites (e.g., LinkedIn), private forums, and subscription-based data services, fall outside the scope of this pipeline, as authenticated access raises distinct legal and ethical considerations that are beyond the technical evaluation conducted here. Upwork.com falls into this category: we include it in the extraction experiment using pages captured during authenticated browsing sessions, but exclude it from the retrieval demonstration because unauthenticated retrieval returns a login wall rather than page content. Similarly, platforms that deploy device attestation or app-native APIs (e.g., Instagram, TikTok), where content is never served as retrievable HTML regardless of the infrastructure used, are outside the scope of the methods evaluated. The escalation ladder is designed for publicly accessible web pages where content is in principle retrievable. An illustrative escalation trace for the retrieval layer is reported in Section 6. Next, we discuss how GenAI is augmenting the data extraction component of the process.

## 5. GenAI is Transforming Web Data Extraction

LLM-based approaches to web data extraction offer several potential advantages over traditional methods. First, AI-powered scrapers are more resilient to website changes, as they can adapt to shifts in layout or structure without requiring manual rewrites of parsing logic. Second, they significantly reduce the technical barrier by allowing users to specify their data needs using natural language instead of writing HTML-parsing scripts. These tools also offer flexible, field-level extraction, allowing users to request any combination of data points (e.g., text, prices, images, ratings) using natural language. Third, LLMs can process unstructured or semi-structured content that would require additional downstream processing under traditional approaches.

Accordingly, several commercial and open-source tools have emerged that apply LLMs to web scraping. According to the ROSS Index Q3 2024 report (Runa Capital 2024), three of the top trending open-source startups are web scraping tools: ScrapeGraphAI (ScrapeGraphAI 2024), Firecrawl (Mendable AI 2024), and Jina (Jina AI 2024). Major players like Bright Data, Apify, and Oxylabs have also integrated AI capabilities into their enterprise offerings. For example, Oxylabs launched OxyCopilot, an AI assistant for web scraping that enables users to generate parsing instructions using only a URL and natural language prompts as input (Oxylabs 2024). Additionally, ScrapeGraphAI provides APIs that are designed to convert unstructured web content into structured JSON format using LLMs (ScrapeGraphAI 2024).

Having examined the retrieval layer in Section 4, we now turn to the extraction layer, which is the primary focus of this paper. More precisely, we examine how LLMs can be used to reliably parse and structure content from previously retrieved HTML or screenshots. We restrict attention to scenarios in which the target website does not expose a structured API.[^12] Although many modern platforms provide well-documented APIs that return data in structured form, a substantial fraction of web data remains accessible only through rendered HTML pages.

We next present three AI-powered data scraping methods and discuss how they work, along with their benefits and limitations. We evaluate these methods empirically across 6,000 web pages from six domains and report the results in Section 6. Additionally, we provide an interactive platform with a step-by-step guide to implement these AI-powered methods (the complete technical specifications can be found in the appendix).

Beyond the three AI-powered methods discussed in this paper, the simplest approach is to directly query an LLM with web search capabilities to extract information from a specific web page. In this setup, the user provides a URL and describes the data they wish to retrieve. For example, one might supply an Amazon product link and ask: “Please extract the price, average rating, and number of reviews from this product page.” This method is remarkably accessible, requiring no technical expertise and only minimal code for LLM API integration.

However, as we show in Section 6, testing this approach—referred to here as the naive AI method—on a sample of 6,000 URLs revealed significant reliability issues, rendering it unsuitable for production use.[^13] The results were highly inconsistent, even when querying the same URL multiple times under identical conditions. In many cases, the API returned incomplete responses, claiming that key information was unavailable, even though the data was clearly present on the web page. In other instances, the API failed to access the content altogether, returning generic error messages indicating it could not retrieve the requested item from the provided URL. Based on these results, the naive AI method is not recommended for production use in its current form. Whether continued improvements in LLM web browsing capabilities will eventually close this reliability gap remains an open question.

When using ChatGPT’s web browsing capabilities via the consumer-facing user interface (UI), the results tend to be more accurate and reliable, although this approach is less scalable, as discussed in Section 6.[^14] For complete technical implementation details of the web search API scraping, see Appendix A.

### 5.1. Method 1: AI-Powered Code Generation

AI coding assistants have experienced growing adoption among software developers. According to the 2024 Stack Overflow Developer Survey, 76% of respondents are already using or planning to use AI tools in their development processes (Stack Overflow 2024). In the context of web scraping, developers can now provide an LLM with a sample of the HTML of a target website and request a script to extract specific information from similar pages. The resulting script can be deployed and reused across pages with similar structures, without further LLM involvement.

This method follows a three-step process. First, the user inspects the structure of the target website by viewing the source page or using browser developer tools to locate the HTML elements that contain the desired data. Second, the user provides a sample of this HTML to the LLM, along with clear instructions specifying which data fields to extract and in what format. Third, the LLM generates a complete scraping script based on the provided HTML structure that can be deployed for production use.

Recent LLM releases have demonstrated strong performance on code generation benchmarks. For instance, Claude Opus 4.7 (Anthropic 2026a) achieved 87.6% on SWE-bench Verified and 64.3% on SWE-bench Pro,[^15] and the subsequently released Claude Opus 4.8 (Anthropic 2026b) improved further to 69.2% on SWE-bench Pro, suggesting that code generation quality is unlikely to be a binding constraint for scraping tasks of moderate complexity. We next discuss the benefits and limitations of this method.

#### 5.1.1. Benefits

**Reduced development time:** This approach reduces the time required to develop a functional scraper. Since the generated code is tailored to the specific website structure provided by the developer, it can achieve accuracy comparable to that of a manually coded scraper.

**No ongoing AI costs:** Once the code is generated, it runs independently of the LLM, eliminating the need to repeatedly query the AI model. Ongoing data collection therefore incurs no per-query LLM costs, making this method economically equivalent to traditional scraping once the script has been generated.

**Customizable and inspectable:** The generated code is fully inspectable and editable. If the LLM’s initial output is not perfect, developers can refine it manually or iterate via further prompting. This process can yield a library of site-specific scrapers that are maintained like conventional code but developed with substantially less upfront engineering effort.

#### 5.1.2. Limitations

**Website and page specificity:** Scripts generated for one website are not transferable to others. For example, parsing logic tailored to Amazon product pages will not function correctly on Walmart or Best Buy, as each site uses distinct HTML structures. Variation across page types within the same site can also require separate scripts.

**High maintenance requirements:** Any change in a website’s design, such as a renamed CSS class or an adjustment in layout, may break the scraper, requiring the code to be regenerated or manually updated using a new HTML sample. This fragility is also present in traditional scraping approaches. Method 1 reduces the engineering effort required to build site-specific scrapers while preserving the accuracy and cost profile of traditional approaches. Its primary drawbacks are site specificity and susceptibility to breakage when target websites change. Guidance on when this method is preferable relative to Methods 2 and 3 is discussed in Section 7. For complete technical implementation details of Method 1, see Appendix B.

### 5.2. Method 2: LLM Automation with Cleaned HTML

The availability of LLMs with long context windows makes it possible to feed HTML pages directly to the model for extraction, without writing site-specific parsing code. Method 2 works by programmatically fetching a web page’s HTML and feeding it to an LLM to extract the desired information. To improve extraction reliability and reduce token costs, the HTML can be pre-processed to remove irrelevant sections, such as navigation bars, footers, or advertisements, retaining only the primary content of the page. The user then provides a plain-language prompt describing the desired data, and the LLM returns the requested information in a structured format.

#### 5.2.1. Benefits

**Cross-platform flexibility:** Because extraction is driven by a natural language prompt rather than site-specific selectors, the same pipeline can be applied across multiple websites with minimal reconfiguration. Unlike Method 1, which relies on site-specific scraping scripts, Method 2 can use a single generalized prompt to handle different HTML layouts. This significantly reduces development effort and facilitates scaling across diverse data sources and website types.

**Natural language interface:** The ability to define extraction requirements in plain language lowers the barrier to entry, reducing the need for users to understand HTML structure or work with CSS selectors. Rather than writing XPath expressions or using libraries like BeautifulSoup, developers can describe the data they want to extract in natural language. That said, coding expertise remains valuable, particularly when debugging, refining prompts, or integrating the output into larger workflows.

#### 5.2.2. Limitations

**Ongoing AI costs:** Unlike Method 1, this approach requires calling an LLM API for each extraction task, resulting in ongoing costs that scale with usage volume. As shown in our empirical results in Section 6, the average API cost using Llama 3.1 8B Instruct was approximately \$0.00042 per scraped page.

**Reliability and the “needle in a haystack” problem:** LLMs can struggle to accurately extract specific data points from large, complex HTML documents, particularly when irrelevant sections are not removed beforehand. Modern web pages frequently contain thousands of markup lines, of which only a small fraction corresponds to the target content. Without adequate pre-processing, relevant signals may be obscured by surrounding noise.

**Validation overhead:** Validating LLM-generated outputs can introduce considerable overhead, particularly in applications where data accuracy is critical. Ensuring the reliability of extracted information often requires additional verification, adding complexity to the overall workflow.

**Processing speed and latency:** Each extraction involves sending HTML content to an external API and waiting for the LLM’s response, which introduces latency relative to local parsing. In our tests using Llama 3.1 8B via OpenRouter, processing latency ranged from 7 to 33 seconds per page.

To illustrate the method, we developed a script that fetches and cleans HTML from an online listing. The cleaning process reduces the volume of data by eliminating irrelevant elements such as navigation menus, scripts, and styling information, while preserving the core content. For example, on a typical vehicle listing from cars.com, our pre-processing reduced the HTML size from 2,155,428 to just 47,644 characters; namely, a 97.8% reduction. This cleaned HTML can then be processed by an LLM to extract structured data such as vehicle specifications, price, seller details, and mileage, as illustrated in Figure 2. For complete technical implementation details of Method 2, see Appendix C.

Method 2 trades site specificity for generality. More precisely, a single prompt-based pipeline can operate across diverse website structures at the cost of ongoing API expenditure and sensitivity to HTML complexity. Guidance on when this method is preferable is discussed in Section 7.

### 5.3. Method 3: Vision-Enabled LLMs

This method bypasses HTML parsing entirely by using images of web pages. A vision-capable LLM is provided with screenshots of the target page along with a prompt specifying the fields that need to be extracted. Screenshots can be captured programmatically using browser automation tools such as Selenium, which navigate to the target page, render its content, and capture the visible portion. For longer pages, Selenium can scroll automatically and take multiple sequential screenshots to cover the entire page.

#### 5.3.1. Benefits

**Rendered content capture:** Since screenshots are taken from a fully rendered browser session, this method captures dynamically loaded content that may not appear in raw HTML, including JavaScript-rendered elements.

![Figure 2](figs/figure-2.png)

**Figure 2** Cleaned HTML from a vehicle listing on cars.com, provided to an LLM with a structured extraction prompt. The model returns the requested fields in a structured format.

**Cross-platform compatibility:** Like Method 2, this approach is not tied to any specific website, allowing the same LLM to process screenshots from a variety of websites using a single prompt. This reduces the need for site-specific configuration.

**Accessibility for non-technical users:** The screenshot-based input is more intuitive than raw HTML for users without web development experience, hence lowering the practical barrier to adoption for non-technical users.

#### 5.3.2. Limitations

**Extraction reliability:** As with Method 2, the extraction accuracy depends on the LLM’s ability to correctly interpret the provided input. Vision-enabled LLMs may misinterpret visual elements or produce incorrect outputs when extracting data from screenshots, resulting in errors such as incorrect prices or missing fields.

**Ongoing AI costs:** Each page requires one or more screenshots to be processed through a vision-capable LLM, resulting in per-page API costs. In our experiments, processing a single screenshot with Mistral Small 3.2 24B costs \$0.00015, though the total cost per page depends on the number of screenshots and image resolution used.

**Processing speed and latency:** As with Method 2, each extraction requires a round-trip API call, hence introducing latency relative to local parsing. In our tests using Mistral Small 3.2 24B via OpenRouter, processing four screenshots of a single web page resulted in latencies ranging from 12 to 49 seconds.

Method 3 distinguishes itself by its ability to capture fully rendered page content without requiring HTML access, making it applicable in contexts where DOM-based extraction is impractical. Its main trade-offs are per-page API costs and sensitivity to visual layout variability. A structured comparison of the three methods, including recommended use cases, is provided in Section 7. For complete technical implementation details of Method 3, see Appendix D.

## 6. Empirical Performance Comparisons

### 6.1. Methodology

We conducted two empirical evaluations, one for each layer of the scraping pipeline. The first is a retrieval experiment that assesses the LLM-guided escalation ladder presented in Section 4, whereas the second is an extraction experiment that compares the five scraping approaches across six domains. Both experiments draw on a shared dataset, which we describe next.

#### 6.1.1. Dataset and Content Delivery

We assembled a dataset of 1,000 randomly selected pages from each of six websites spanning diverse content types and HTML structures: amazon.com (e-commerce), cars.com (vehicle listings), upwork.com (freelance marketplace), reuters.com (news media), wikipedia.org (encyclopedic content), and finance.yahoo.com (financial data), for a total of 6,000 web pages. For replicability purposes, our complete code and data are available at <https://github.com/genai-data-scraping/genai-data-scraping/tree/review>.

The six domains differ in how they deliver content. Cars.com, upwork.com, and wikipedia.org serve their primary content in the initial HTML response and require no browser automation for access. The remaining three domains rely on JavaScript rendering: finance.yahoo.com populates real-time stock price data dynamically, reuters.com loads news article bodies and metadata dynamically, and amazon.com renders certain fields such as price and product availability after the initial response. For these three domains, we used Selenium to fully render each page before extraction, ensuring that dynamically loaded fields were accessible to all methods under identical conditions. Upwork.com additionally serves freelancer profiles only to authenticated sessions; the Upwork pages used in the extraction experiment were therefore captured during authenticated browsing. For this reason, Upwork is included in the extraction experiment but excluded from the retrieval experiment, where unauthenticated retrieval would return only a login wall.

#### 6.1.2. Retrieval Experiment

The retrieval demonstration applies the four-level escalation ladder to 500 representative URLs drawn from five domains (amazon.com, cars.com, reuters.com, wikipedia.org, and finance.yahoo.com); upwork.com is excluded for the reason noted above. The purpose of this experiment is to establish a capability rather than benchmark performance: we show that an LLM can generate correct, executable retrieval code at each level from a natural language description and the target URL alone, with no domain-specific hand-coding, and that the pipeline correctly detects failure and escalates until retrieval succeeds. For each URL, the ladder is applied in sequence from Level 1 (plain HTTP) upward, escalating to the next level only when the current level fails to return the page’s primary content block, assessed programmatically against content markers. We emphasize that the level at which a given URL succeeds is not a fixed property of the target domain: it depends on transient network and infrastructure conditions (proxy availability, rate-limiting state, and connection behavior at request time) and thus varies across runs. This variability is precisely what motivates an automatic escalation mechanism rather than a predetermined per-site configuration. Across these 500 URLs, the escalation ladder ultimately returned the target content on every page; we therefore report a single representative trace as an illustration rather than a per-URL results table.

#### 6.1.3. Extraction Experiment

The extraction experiment compares five approaches: the traditional baseline, the naive AI method (in both its API and UI variants), and Methods 1–3. All approaches were evaluated on the full 6,000-page dataset, with the exception of the naive AI UI variant. Because that variant requires manual operation through the consumer chat interface and cannot be driven programmatically at scale, it was evaluated on a representative subset of 100 pages from each website.

**Data fields.** For each website, we extracted specific data fields that represent information typically collected for market intelligence purposes:

- **Amazon.com:** product name, price (including identification of discounts and original prices), brand, number of reviews and average rating, and product features and specifications.

- **Cars.com:** vehicle model, listed price, seller location, mileage, and vehicle features and specifications.

- **Upwork.com:** freelancer name, hourly rate, full profile description, number of jobs completed, and total number of hours worked.

- **Reuters.com:** article headline, publication date, publication time, author name, and the first paragraph of the article.

- **Wikipedia.org:** article title, first paragraph of the article, key facts from the infobox (where present), table of contents, and the last edited date.

- **Yahoo Finance:** company name, current stock price, price change and percentage change (relative to the previous trading day’s closing price), market capitalization, and the 52-week price range.

**Traditional baseline.** Our traditional baseline uses standard Python web scraping libraries, namely, Beautiful Soup 4.11.1 for HTML parsing and Selenium 4.8.0 with ChromeDriver for browser automation. For websites serving content dynamically, we used Selenium to render JavaScript-loaded content before parsing; for the remainder, Beautiful Soup was applied directly to the fetched HTML, using CSS selectors and XPath expressions to locate the target fields (e.g., `span.a-price-whole` for Amazon prices). Development involved manual inspection of target pages using browser developer tools, followed by site-specific selector development, with each scraper developed and optimized for its target website. The 100% accuracy achieved by this method reflects this dedicated per-site engineering effort and carries zero cross-site reusability.

#### 6.1.4. Evaluation Metrics and Verification Process

For the retrieval experiment, we report the level reached at each step of the escalation trace together with the per-level outcome and the retrieved content size; cost and latency are reported as observed in the demonstration run and not presented as benchmark statistics.

The extraction performance was assessed using the four metrics below, all evaluated through manual verification against human-labeled ground truth.

- **Accuracy:** the percentage of extracted fields that are correct, verified against manually labeled ground truth values. A field was considered incorrect if any part of the extracted information was inaccurate, such as an incorrect price or a misidentified feature. For example, if a page contains five expected fields and the scraper extracts four—three correctly and one with an error—the resulting accuracy is 75%. This score is computed for each page and averaged across the full sample of 6,000 pages.

- **Completeness:** the percentage of expected fields successfully extracted from each page, regardless of accuracy. A field was marked as missing if it was present on the page but not extracted. For example, if five fields are expected and four are extracted, even if one is inaccurate, the completeness is 80%. This metric focuses solely on coverage, not correctness.

- **Average cost per scrape:** the processing cost per page based solely on LLM API fees, excluding infrastructure expenses such as proxy management or server resources.

- **Average LLM processing time:** the time required to extract data from a single page, measured from the moment the API request is sent to receiving a complete response.

### 6.2. Retrieval Layer Results

Table 1 presents an illustrative escalation trace for a single cars.com listing, chosen because it exercises all four levels of the ladder. As we can see, plain HTTP requests (Level 1) and requests with realistic browser headers (Level 2) both returned 403 Forbidden responses. The Level-3 headless browser, despite stealth configuration, was served a Cloudflare challenge page rather than the listing content (5,424 characters of challenge markup). Only after escalation to the managed proxy service at Level 4 was the full listing retrieved (244,419 characters). At every level, the retrieval code was generated by the LLM from a natural language description of the level’s requirements and the target URL, with no domain-specific hand-coding. This trace demonstrates two points: (1) the LLM produces working retrieval code across all four infrastructure tiers, and (2) the escalation logic correctly identifies a production-grade anti-scraping defense and autonomously climbs past it. Two further aspects of the trace are worth highlighting. First, the retrieval succeeded on every repetition of the process: although the level at which success occurred varied across runs, the ladder as a whole returned the requested information on every attempt, using a single pipeline containing no hard-coded, site-specific logic. Second, the LLM was provided with the output of each failed retrieval attempt and conditioned its next code generation on that feedback; for instance, observing that a bare request was blocked and responding by generating a request with a realistic browser-header profile at the next level, or recognizing that the Cloudflare challenge returned at Level 3 and escalating to managed-proxy retrieval. The escalation was therefore not a blind, fixed sequence but a feedback-driven process in which observed failures informed each subsequent attempt.

### 6.3. Extraction Layer Results

As summarized in Tables 2 and 3, all AI-powered extraction methods except the naive AI approach achieve near-perfect or perfect accuracy and completeness across all six domains, indicating that LLM-based extraction is robust to the structural diversity represented in our sample.[^16] The vision-based method (Method 3) incurs a consistent cost of approximately \$0.00063 per page across all six domains, since it processes a fixed number of screenshots regardless of HTML complexity. This predictable pricing model makes it easy to allocate the budget for large-scale scraping operations.

**Table 1** Illustrative retrieval escalation trace for a single cars.com listing, demonstrating the four-level ladder. At each level the LLM generates retrieval code from a natural language description of the level’s requirements and the target URL; no domain-specific hand-coding or code caching is used.

$$
\begin{array}{clll}
\hline
\textbf{Level} & \textbf{Retrieval method} & \textbf{Outcome} & \textbf{Content} \\
\hline
1 & \text{Plain HTTP requests} & \text{Failed — 403 Forbidden} & \text{—} \\
2 & \text{Requests + browser headers} & \text{Failed — 403 Forbidden} & \text{—} \\
3 & \text{Playwright headless (stealth)} & \text{Failed — Cloudflare challenge (Ray ID)} & \text{5,424 chars} \\
4 & \text{ScrapingBee managed proxy (JS render)} & \text{Success — full listing retrieved} & \text{244,419 chars} \\
\hline
\end{array}
$$

**Notes:**

a) The level at which a given URL succeeds is not a fixed property of the domain; it varies across runs with transient network and infrastructure conditions.

b) In production, a working script can be cached and reused across URLs on the same domain, reducing LLM cost to a one-time per-domain expense. We generate fresh code per URL to evaluate LLM generation capability in isolation rather than script reuse.

Cost and latency varied substantially with level reached and network conditions (\$0.002–\$0.026 per URL; 10s–2min) and are not reported as point estimates. Infrastructure costs at L4 are excluded as they are vendor-dependent.

Table 3 reports the per-domain breakdown of accuracy and completeness for the three AI-powered methods, confirming that the aggregate results hold across all six websites individually.

The direct HTML method (Method 2) shows variable costs depending on the website’s structure and the effectiveness of content filtering. After applying our standard cleaning process, amazon.com pages retained approximately five times more characters than cars.com listings, which directly translates into proportionally higher API costs. Website-specific tuning of the cleaning logic could reduce these costs further; for instance, adding Amazon-specific filters to remove navigation elements and recommendation panels would lower the retained character count and the resulting per-page cost.

Processing speed presents another practical consideration. Traditional scraping and Method 1 operate locally and require no API calls, resulting in near-instantaneous extraction. Methods 2 and 3 introduce latency due to external API dependencies, with average processing times of 18 and 23 seconds per page, respectively. In practice, parallel processing across multiple pages will reduce the effective throughput cost of this latency substantially.

**Table 2** Empirical comparisons of the different data scraping methods across all six domains.

$$
\begin{array}{lcccccc}
\hline
\textbf{Metric} & \textbf{Traditional} & \mathrlap{\kern-.7em\textbf{Naive AI Method}} &  & \textbf{AI-Assisted} & \textbf{Direct HTML} & \textbf{Vision-Based} \\
 & \textbf{Method}^{\mathrm{g}} & \textbf{API} & \textbf{UI} & \textbf{Code Generation}^{\mathrm{f}} & \textbf{Extraction} & \textbf{Analysis} \\
 &  &  &  & \textbf{(Method 1)} & \textbf{(Method 2)} & \textbf{(Method 3)} \\
\hline
\text{Accuracy} & 100\% & 68.3\%^{\mathrm{a}} & 87.4\%^{\mathrm{a}} & 100\% & 98.6\% & 98.1\% \\
\text{Completeness} & 100\% & 54.1\%^{\mathrm{a}} & 89.2\%^{\mathrm{a}} & 100\% & 100\% & 100\% \\
\text{Cost per scrape} & \text{\$0} & \text{\$0.0386} & \text{\$0} & \text{\$0} & \sim\text{\$}0.00042^{\mathrm{b}} & \sim\text{\$}0.00063^{\mathrm{c}} \\
\text{LLM Processing time} & \text{N/A} & \sim 4\mathrm{s} & \sim 4\mathrm{s} & \text{N/A} & \sim 18\mathrm{s}^{\mathrm{d}} & \sim 23\mathrm{s}^{\mathrm{e}} \\
\text{LLM used} & \text{N/A} & \begin{array}{c}\text{GPT-4o mini}\\\text{Search Preview}\end{array} & \begin{array}{c}\text{ChatGPT}\\\text{(web search)}\end{array} & \begin{array}{c}\text{Claude}\\\text{Sonnet 4.6}\end{array} & \begin{array}{c}\text{Llama 3.1 8B}\\\text{Instruct}\end{array} & \begin{array}{c}\text{Mistral Small}\\\text{3.2 24B}\end{array} \\
\hline
\end{array}
$$

**Notes:**

a) The accuracy and completeness values for the naive AI method suffer from significant variability across websites and are not reproducible, as demonstrated in Table 4.

b) Cost varies significantly based on HTML complexity after cleaning: from \$0.00018 for cars.com (simpler structure) to \$0.0012 for amazon.com (more retained content after HTML cleaning).

c) Vision-based analysis cost of \$0.00063 is based on processing four screenshots per page with $3024 \times 1714$ dimensions. Cost varies with both the number of screenshots and image dimensions.

d) Processing time ranges from 7 to 33 seconds across all websites, with an average of 18 seconds.

e) Processing time ranges from 12 to 49 seconds with an average of 23 seconds across all websites.

f) For Method 1, we generated scraping scripts using a single prompt with detailed requirements. We then compared the AI-generated code to our traditional scraping implementation to ensure equivalent logic and functionality; when necessary, we applied iterative prompt refinements.

g) The traditional baseline was implemented with Beautiful Soup 4.11.1 and Selenium 4.8.0 (ChromeDriver), using site-specific CSS selectors and XPath expressions developed independently for each website. Its 100% accuracy reflects dedicated per-site engineering effort and carries zero cross-site reusability.

These results point to a partial democratization characterization of web scraping. The three reliable AI-powered methods achieve near-perfect accuracy and meaningfully reduce the engineering effort required relative to traditional scraping, hence lowering the barrier to entry for users with moderate technical expertise. However, complete democratization allowing non-technical users to conduct reliable, production-grade scraping without any coding is not yet achievable, because the most accessible approach (the naive AI method) exhibits the reliability issues we quantify next.

**Table 3** Per-domain accuracy and completeness for the three AI-powered methods.

$$
\begin{array}{lccc|ccc}
\hline
 &  & \textbf{Accuracy} &  &  & \textbf{Completeness} &  \\
\textbf{Domain} & \textbf{Method 1} & \textbf{Method 2} & \textbf{Method 3} & \textbf{Method 1} & \textbf{Method 2} & \textbf{Method 3} \\
\hline
\text{amazon.com} & 100\% & 97.8\% & 97.2\% & 100\% & 100\% & 100\% \\
\text{cars.com} & 100\% & 98.4\% & 98.0\% & 100\% & 100\% & 100\% \\
\text{upwork.com} & 100\% & 98.6\% & 97.8\% & 100\% & 100\% & 100\% \\
\text{reuters.com} & 100\% & 99.2\% & 98.8\% & 100\% & 100\% & 100\% \\
\text{wikipedia.org} & 100\% & 99.4\% & 99.2\% & 100\% & 100\% & 100\% \\
\text{finance.yahoo.com} & 100\% & 98.2\% & 97.6\% & 100\% & 100\% & 100\% \\
\hline
\textbf{Overall} & \mathbf{100\%} & \mathbf{98.6\%} & \mathbf{98.1\%} & \mathbf{100\%} & \mathbf{100\%} & \mathbf{100\%} \\
\hline
\end{array}
$$

### 6.4. Stability Test for the Naive AI Method

The reliability issues observed for the naive AI method motivated a more systematic quantification of its variability. In this test, we limit the scope to the web search API, since this is the only scalable implementation that could be considered for production purposes.

We randomly selected 30 URLs from each of the six websites (amazon.com, cars.com, upwork.com, reuters.com, wikipedia.org, and finance.yahoo.com), for a total of 180 web pages (i.e., a 3% random sample of our dataset). For each URL, we performed 100 independent extraction attempts using the same prompt and API configuration, resulting in 18,000 runs in total. We employed a two-level aggregation to capture variability both within individual URLs and across websites. At the URL level, we computed accuracy and completeness statistics across the 100 runs for each page; at the website level, we averaged these statistics across the 30 URLs per domain.

Table 4 reveals substantial reliability concerns. Across 18,000 independent extraction attempts, the method exhibits substantial variability both within individual URLs and across websites. For amazon.com, accuracy across 3,000 attempts ranged from 0% to 75%, with a mean of 37.7%, meaning the method never once achieved perfect extraction on this domain. Completeness shows similarly erratic behavior, with some attempts retrieving no fields whatsoever from pages where all target data was clearly present. This degree of within-URL variability, where the same queries to identical pages produce outcomes ranging from complete failure to near-complete success, renders the naive AI method unsuitable for production pipelines requiring consistent, verifiable output.

**Table 4** Naive AI method stability analysis.

$$
\begin{array}{lcccc|cccc}
\hline
\textbf{Website} &  & \mathrlap{\;\textbf{Accuracy}} &  &  &  & \mathrlap{\;\textbf{Completeness}} &  &  \\
 & \textbf{Mean} & \textbf{Mean SD} & \textbf{Min} & \textbf{Max} & \textbf{Mean} & \textbf{Mean SD} & \textbf{Min} & \textbf{Max} \\
\hline
\text{amazon.com} & 37.7\% & 15.4 & 0\% & 75\% & 72.9\% & 17.8 & 0\% & 100\% \\
\text{cars.com} & 94.3\% & 5.4 & 0\% & 100\% & 43.2\% & 3.1 & 0\% & 100\% \\
\text{upwork.com} & 77.8\% & 35.0 & 0\% & 100\% & 48.4\% & 23.2 & 0\% & 100\% \\
\text{reuters.com} & 25.4\% & 18.3 & 0\% & 75\% & 64.8\% & 22.1 & 0\% & 100\% \\
\text{wikipedia.org} & 65.0\% & 4.2 & 0\% & 80\% & 96.5\% & 14.2 & 0\% & 100\% \\
\text{finance.yahoo.com} & 62.1\% & 2.8 & 0\% & 100\% & 95.8\% & 16.0 & 0\% & 100\% \\
\hline
\textbf{Overall} & \mathbf{60.4\%} & \mathbf{13.5} & 0\% & 100\% & \mathbf{70.3\%} & \mathbf{16.1} & 0\% & 100\% \\
\hline
\end{array}
$$

### 6.5. Failure Modes and Scope Limitations

The methods evaluated in this paper operate most reliably within a specific scope, and characterizing where they fail is as important as documenting where they succeed. We identify failure modes for the extraction methods below.

At the extraction layer, each method has its own specific failure mode. Method 1 (AI-assisted code generation) produces site-specific scripts that break when the target modifies its HTML structure (e.g., a renamed CSS class or reorganized DOM hierarchy is enough to invalidate the generated parser), and this is a fragility it shares with traditionally coded scrapers. Method 2 (direct HTML extraction) degrades when cleaned HTML remains excessively large or deeply nested, as the relevant signal may be diluted by surrounding content even after boilerplate removal; the quality of the cleaning logic is therefore a binding constraint on reliability. Method 3 (vision-based extraction) is sensitive to visual layout: pages with dense tables, small fonts, overlapping elements, or content spread across many scroll positions can yield misidentified or missing fields. These failure modes are consistent with the literature on LLM-based web extraction (Bohra et al. 2025, Brach et al. 2026) and inform the method selection guidance in Section 7.

The scope of this paper is bounded to publicly accessible web pages where content is retrievable without authentication and the target information is present in the rendered HTML or visual representation of the page. This covers a large and practically significant class of business use cases including competitive price monitoring, product catalog aggregation, freelance market analysis, news monitoring, and public financial data collection. However, it excludes platforms that require login credentials or deploy anti-scraping defenses that exceed the methods’ demonstrated capability.

## 7. Method Selection Guidance

The empirical results reported in Section 6, combined with the failure mode characterization in Section 6.5, provide a basis for structured guidance on method selection. The appropriate choice among the four approaches depends on several practical dimensions: the technical expertise available to the practitioner, the number of target websites, the required scale of extraction, budget considerations, tolerance for ongoing maintenance, and the accessibility tier of the target sites. Table 5 summarizes our recommendations across these dimensions.

**Table 5** Method selection guidance by practitioner profile and operational context.

$$
\begin{array}{lllll}
\hline
\textbf{Dimension} & \textbf{Traditional} & \begin{array}{l}\textbf{Method 1 (Code}\\\textbf{Gen.)}\end{array} & \begin{array}{l}\textbf{Method 2 (HTML}\\\textbf{Extr.)}\end{array} & \textbf{Method 3 (Vision)} \\
\hline
\begin{array}{l}\text{Technical expertise}\\\text{required}\end{array} & \text{High} & \text{Moderate} & \text{Low–Moderate} & \text{Low} \\
\begin{array}{l}\text{Number of target}\\\text{sites}\end{array} & \text{Single} & \text{Single} & \text{Multiple} & \text{Multiple} \\
\text{Ongoing API cost} & \text{None} & \text{None} & \begin{array}{l}\text{Low}\\\text{(\$0.00042/page)}\end{array} & \begin{array}{l}\text{Low}\\\text{(\$0.00063/page)}\end{array} \\
\begin{array}{l}\text{Maintenance}\\\text{burden}\end{array} & \text{High} & \text{Moderate} & \text{Low} & \text{Low} \\
\begin{array}{l}\text{Cross-site}\\\text{generality}\end{array} & \text{None} & \text{None} & \text{High} & \text{High} \\
\begin{array}{l}\text{Accuracy}\\\text{(empirical)}\end{array} & 100\% & 100\% & 98.6\% & 98.1\% \\
\text{Best suited for} & \begin{array}{l}\text{High-volume,}\\\text{single-site}\\\text{production pipelines}\end{array} & \begin{array}{l}\text{Rapid development}\\\text{of site-specific}\\\text{scrapers}\end{array} & \begin{array}{l}\text{Multi-site}\\\text{aggregation with}\\\text{moderate HTML}\\\text{complexity}\end{array} & \begin{array}{l}\text{Visual or dynamic}\\\text{content;}\\\text{non-technical teams}\end{array} \\
\hline
\end{array}
$$

We elaborate on the key tradeoffs below.

**Level of democratization.** The accessibility gains from AI-powered scraping are best understood as a spectrum that varies by user profile rather than being a binary outcome. The first level concerns users with no technical background at all. For this group of users, only the naive AI method may truly be accessible, and our stability analysis shows that it often remains unsuitable for production use. The second level concerns users with minimal coding ability but no web-development expertise. For this group, Method 3 (vision-based extraction) represents the largest reduction in barriers: it requires no knowledge of HTML, CSS selectors, or XPath, operating instead on screenshots and a natural-language prompt, and it is the lowest-barrier reliable method in our evaluation. Method 2 (direct HTML extraction) is also substantially more accessible than traditional scraping, though it still requires writing some code to retrieve and clean HTML. The third level concerns experienced developers. For this group of users, Method 1 (AI-assisted code generation) sharply reduces development time by automating scraper construction, even though the expertise needed to validate and maintain the generated code remains comparable to traditional scraping. The elusive end of the democratization spectrum is thus confined to fully non-technical users relying on the naive method, while users with limited or moderate technical backgrounds can realize substantial, concrete gains through Methods 2 and 3.

**When to use traditional methods.** Traditional scraping remains the appropriate choice when extraction volume is high, ongoing API costs must be minimized, and the target website is stable and well understood. It requires the highest upfront engineering investment and carries the highest maintenance burden, but eliminates per-query costs. It is most suitable for established production pipelines targeting a fixed set of websites where HTML structure changes infrequently.

**When to use Method 1.** Method 1 is most appropriate when a user needs to scrape a single website rapidly without incurring ongoing API costs. It offers a similar accuracy to traditional scraping once the generated script is validated, but requires substantially less development time. It is well-suited for users who need to collect data from a specific website for a one-time or recurring study, and who have sufficient programming knowledge to inspect, validate, and maintain the generated code. It is not appropriate for multi-site aggregation, as each new target may require a separate script.

**When to use Method 2.** Method 2 is most appropriate when data must be aggregated across multiple websites with heterogeneous HTML structures, or when the target website changes frequently enough to make code-based approaches impractical to maintain. Its natural language interface reduces the barrier to entry relative to both the traditional method and Method 1, though some programming knowledge remains necessary for HTML retrieval, cleaning, and output integration. The per-page API cost of approximately \$0.00042 is modest and scales predictably with volume. Practitioners should be aware that cleaning logic quality is often a binding constraint on reliability, and that very large or poorly structured HTML pages may require additional pre-processing effort.

**When to use Method 3.** Method 3 is most appropriate when the target content is rendered dynamically and is difficult to access via HTML parsing, or when the user has limited web development expertise. Its screenshot-based input is the most intuitive of the different AI-based approaches and requires no knowledge of HTML structure. Its primary limitations are sensitivity to visual layout variability and the need for multiple screenshots on longer pages, which increases both cost and latency. It is particularly well-suited for non-technical teams that need to extract data from visually consistent page templates across multiple sources.

**When to avoid the naive AI method.** The naive AI method, directly querying an LLM with a URL, should not be used in production data pipelines requiring consistent, verifiable output (at least as of now). As documented in Section 6, the accuracy for the same URLs under identical conditions ranges from 0% to 100% across repeated attempts, making the results neither reproducible nor reliable. It may be acceptable for informal, one-off data lookups where approximate results are sufficient and no downstream processing crucially depends on the output.

**A note on model choice.** Our empirical results were obtained using specific LLMs selected for cost-effectiveness and accessibility: Claude Sonnet 4.6 for code generation, Llama 3.1 8B Instruct for HTML extraction, and Mistral Small 3.2 24B for vision analysis. Users with access to more advanced models may potentially achieve a higher accuracy on complex or ambiguous pages, particularly for Methods 2 and 3. However, our results suggest that even modestly sized models achieve near-perfect accuracy on publicly accessible, moderately structured web pages that constitute the primary use case for these methods. The marginal accuracy gain from frontier models is likely to be most pronounced on high-difficulty pages with dense, ambiguous, or poorly structured content, where the methods described in this paper begin to approach their practical limits.

## 8. Conclusion

This paper explores how GenAI is transforming the critical business operation of web data scraping. We begin by outlining traditional scraping techniques and then examine three AI-powered methods in detail. For each approach, we highlight key benefits and limitations. We also evaluate a simple, user-friendly method that involves querying LLMs directly with URLs; however, our tests reveal that this approach lacks the reliability required for commercial use.

Our evaluation of 6,000 web pages across six application domains shows that AI-powered web scraping methods (excluding the naive approach) consistently achieve near-perfect accuracy. Beyond extraction accuracy, we separate the data scraping pipeline into a retrieval layer and an extraction layer, and show that an LLM-guided escalation ladder can generate retrieval code across infrastructure levels without domain-specific hand-coding, hence reducing the engineering overhead of assembling end-to-end pipelines even where anti-scraping defenses remain an infrastructure constraint.

Organizations have strong incentives to adopt AI-powered web scraping methods, and the method of choice largely depends on internal preferences, technical resources, and specific use cases. These AI-powered approaches substantially lower the barriers to entry, making data extraction far more accessible than with traditional tools. However, the full democratization of web scraping has not yet been realized. While these methods simplify development, they still require a foundational level of technical expertise for setup, pre-processing, and ongoing maintenance. As the web browsing capabilities of LLMs continue to mature and reliability issues are addressed, we envision a future where web scraping is as effortless as submitting a natural language query, truly opening the door to non-technical users and broader adoption. That said, technical support will still be essential to establish and maintain the underlying infrastructure required for large-scale, reliable scraping.

In addition, technical users can now build production-ready scrapers much more efficiently using any of the three AI-powered methods discussed in this paper. These tools enable rapid prototyping across a wide range of websites, allowing developers to shift their focus from low-level parsing logic to higher-level concerns such as architecture, scalability, and system design. For example, the manual effort required to develop and maintain the HTML cleaning logic for Method 2 can be significantly reduced through automation. While the pre-processing itself runs automatically, it relies on code derived from human inspection of a website’s structure. An agentic system could be developed to take over this role by programmatically analyzing new websites to distinguish core content from boilerplate content and generate the necessary cleaning script. This would largely eliminate the upfront manual effort for new sites and the ongoing maintenance.

While AI partially democratizes access to web scraping, enabling more companies (including small entities) to harness data at scale, it also introduces new complexities. Organizations must navigate evolving legal and regulatory frameworks while respecting intellectual property rights and website terms of service. Simultaneously, advancements in cybersecurity are arming websites with increasingly sophisticated detection and blocking tools, creating an ongoing tension between data extractors and content providers. When executed efficiently and ethically, large-scale scraping can offer a significant competitive advantage, but it must be approached with caution and a clear understanding of the evolving legal landscape.

In conclusion, the future of web data extraction will depend not only on advancing technical capabilities but also on building sustainable practices that balance accessibility, reliability, and legal responsibility. As a companion to this paper, we provide an online platform featuring step-by-step tutorials to implement each AI-powered data scraping method, available at <https://genai-for-data-scraping.onrender.com>. For replicability purposes, our code and data are available at <https://github.com/genai-data-scraping/genai-data-scraping/tree/review>. Our goal is to support users in adopting these AI-powered methods and accelerating their data scraping capabilities.

## References

Ahluwalia A, Wani S (2024) Leveraging large language models for web scraping. *arXiv preprint arXiv:2406.08246* URL <http://dx.doi.org/10.48550/arXiv.2406.08246>.

Anthropic (2026a) Introducing Claude Opus 4.7. <https://www.anthropic.com/news/claude-opus-4-7>, accessed: June 2026.

Anthropic (2026b) Introducing Claude Opus 4.8. <https://www.anthropic.com/news/claude-opus-4-8>, accessed: June 2026.

Apify (2024) State of web scraping. URL <https://blog.apify.com/state-of-web-scraping/>.

Arora S, Yang B, Eyuboglu S, Narayan A, Hojel A, Trummer I, Ré C (2023) Language models enable simple systems for generating structured views of heterogeneous data lakes. *Proceedings of the VLDB Endowment* 17(2):92–105, URL <http://dx.doi.org/10.14778/3626292.3626294>.

Barba G, Lezzi M, Lazoi M, Corallo A (2025) Combined use of web scraping and AI-based models for business applications: Research evolution and future trends. *Management Review Quarterly* URL <http://dx.doi.org/10.1007/s11301-025-00551-3>.

Bhardwaj A, Diwan N, Wang G (2026) Beyond BeautifulSoup: Benchmarking LLM-powered web scraping for everyday users. *arXiv preprint arXiv:2601.06301* .

Bohra A, Saroyan M, Melkozerov D, Karufanyan V, Maher G, Weinberger P, Harutyunyan A, Campagna G (2025) WebLists: Extracting structured information from complex interactive websites using executable LLM agents. *arXiv preprint arXiv:2504.12682* .

Boston Consulting Group (2023) Turning genai magic into business impact. *BCG Publications* URL <https://www.bcg.com/publications/2023/maximizing-the-potential-of-generative-ai>.

Brach W, Zuppichini F, Vinciguerra M, Padoan L (2026) ScrapeGraphAI-100k: A large-scale dataset for LLM-based web information extraction. *arXiv preprint arXiv:2602.15189* .

Brin S, Page L (1998) The anatomy of a large-scale hypertextual web search engine. *Computer Networks and ISDN Systems* 30(1-7):107–117, URL <http://infolab.stanford.edu/~backrub/google.html>.

GrowthHackers (2023) Airbnb: The growth story you didn’t know. URL <https://growthhackers.com/growth-studies/airbnb/>.

Hao Q, Cai R, Pang Y, Zhang L (2011) From one tree to a forest: A unified solution for structured web data extraction. *Proceedings of the 34th International ACM SIGIR Conference on Research and Development in Information Retrieval*, 775–784 (ACM).

Jina AI (2024) Jina ai: Multimodal ai solutions. URL <https://jina.ai/>.

Lockard C, Shiralkar P, Dong XL (2019) Openceres: When open information extraction meets the semi-structured web. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, 3047–3056.

McGuire T, Manyika J, Chui M (2012) Why big data is the new competitive advantage. *Ivey Business Journal* URL <https://iveybusinessjournal.com/publication/why-big-data-is-the-new-competitive-advantage/>.

McKinsey & Company (2022) Ai-driven operations forecasting in data-light environments. *McKinsey Insights* URL <https://www.mckinsey.com/capabilities/operations/our-insights/ai-driven-operations-forecasting-in-data-light-environments>.

McKinsey & Company (2024) The state of ai: How organizations are rewiring to capture value. *McKinsey Insights* URL <https://www.mckinsey.com/capabilities/quantumblack/our-insights/the-state-of-ai>.

Mendable AI (2024) Web scraping for devs & agents. URL <https://www.firecrawl.dev/>.

Oxylabs (2024) First ai copilot for building web scrapers. URL <https://oxylabs.io/products/scraper-api/ai-web-scraper-copilot>.

Pushpalatha M, Aravindan MS (2025) Comparative analysis of web scraping methodologies using generative AI. *2025 6th International Conference on Recent Advances in Information Technology (RAIT)* (Dhanbad, India: IEEE), URL <http://dx.doi.org/10.1109/RAIT65068.2025.11088928>.

Runa Capital (2024) Ross index: Top trending open-source startups in q3 2024. URL <https://runacap.com/ross-index/q3-2024/>.

ScrapeGraphAI (2024) Scrapegraphai: Web scraping with ai agents. URL <https://scrapegraphai.com/>.

ScrapeOps (2025) Web scraping market report 2025. URL <https://scrapeops.io/web-scraping-playbook/web-scraping-market-report-2025/>.

Seagate Technology (2017) Data age 2025: The evolution of data to life-critical. Technical report, Seagate Technology, URL <https://www.seagate.com/files/www-content/our-story/trends/files/Seagate-WP-DataAge2025-March-2017.pdf>.

Stack Overflow (2024) Ai | 2024 stack overflow developer survey. URL <https://survey.stackoverflow.co/2024/ai>.

Xu D, Chen W, Peng W, Zhang C, Xu T, Zhao X, Wu X, Zheng Y, Wang Y, Chen E (2023) Large language models for generative information extraction: A survey. *arXiv preprint arXiv:2312.17617* .

Yahoo Finance (2024) Scraping overtakes internal data collection. URL <https://finance.yahoo.com/news/scraping-overtakes-internal-data-collection-133000573.html>.

## Appendix A: Technical Implementation of the Web Search API Method

### A.1. Prerequisites

Before starting, ensure that you have:

- Python 3.7 or higher installed

- Basic familiarity with command line/terminal

- Access to an LLM API (we will use OpenRouter in this example)

### A.2. Step-by-Step Implementation

#### A.2.1. Step 1: Prepare Your Extraction Requirements

Define the specific data fields that you want to extract and the target URL. Create a file called `prompt.txt` that contains your extraction instructions.

```text
Visit the provided URL below and extract the specified information.
Follow these guidelines for accurate results:

- Extract information exactly as it appears on the page
- Make sure the results are complete, reliable, and accurate
- If any requested information is not available or clearly displayed, indicate "Not available" or "Not specified"
- If there are multiple variations of the same information, note all relevant versions
- Return the results in JSON format

Fields to extract:
1. xx
2. xx
3. xx
4. xx
...
```

**Listing 1:** Sample web search extraction prompt

#### A.2.2. Step 2: Create the Complete Web Search Extraction Script

Save the following code as `websearch_extractor.py`:

```python
import requests
import json
import os
import argparse


def extract_with_web_search_api(target_url: str, prompt: str, api_key: str) -> str:
    """Extract data from a URL using LLM with web search capabilities."""
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps({
                "model": "openai/gpt-4o-mini-search-preview",
                "messages": [{"role": "user", "content": f"{prompt}\n\nTarget URL: {target_url}"}],
            })
        )

        if response.status_code != 200:
            raise Exception(f"API request failed with status {response.status_code}")

        response_data = response.json()

        if 'error' in response_data:
            raise Exception(response_data['error'])

        return response_data['choices'][0]['message']['content']

    except Exception as e:
        raise Exception(f"Failed to process URL: {str(e)}")


def main():
    """Main execution function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Extract data from URL using web search API")
    parser.add_argument("url", help="Target URL to extract data from")
    args = parser.parse_args()

    # Get API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable not set")

    # Read prompt
    with open("prompt.txt", 'r', encoding='utf-8') as f:
        prompt = f.read().strip()

    # Extract data and print result
    result = extract_with_web_search_api(args.url, prompt, api_key)
    print(result)


if __name__ == "__main__":
    main()
```

**Listing 2:** Complete web search extraction script

#### A.2.3. Step 3: Testing and Running the Code

1. Create and activate a virtual environment:

   **For macOS/Linux:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

   **For Windows:**

   ```bat
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install the required dependencies:

   ```bash
   pip install requests
   ```

3. Set your OpenRouter API key:

   ```bash
   export OPENROUTER_API_KEY='your-openrouter-api-key'
   ```

4. Update `prompt.txt` with your required data fields and extraction instructions

5. Run the script with your target URL:

   ```bash
   python websearch_extractor.py "https://your-target-url.com"
   ```

#### A.2.4. Step 4: Understanding the Output

The script will do the following:

1. Read your extraction instructions from `prompt.txt`

2. Combine them with your specified data fields and target URL

3. Send the complete prompt to the web search API

4. Display the LLM results on the console

## Appendix B: Technical Implementation of Method 1

### B.1. Prerequisites

Before starting, ensure that you have the following:

- Python 3.7 or higher installed

- Basic familiarity with command line/terminal

- Access to an LLM like ChatGPT, Claude, or other

- HTML content saved in a file called `code.html`

### B.2. Step-by-Step Implementation

#### B.2.1. Step 1: Prepare Your HTML Sample

For this tutorial, we assume that you already have HTML content from your target website saved in a file called `code.html`. This could come from your existing data collection infrastructure, a web scraping API service, or any other source.

Open `code.html` and examine the structure. Look at the patterns of how the data you desire to extract are organized. For example, you might find a structure like the following:

```html
<div class="product-grid">
    <div class="product-item">
        <h3 class="product-title">The Great Gatsby</h3>
        <span class="price">$12.99</span>
        <div class="author">F. Scott Fitzgerald</div>
        <div class="rating">4.5 stars</div>
    </div>
</div>
```

**Listing 3:** Sample HTML structure

To identify the HTML structure for a web page, one can simply visit the website they wish to scrape, locate the data of interest, right-click on it, and select “Inspect Element” to view the underlying HTML code.

#### B.2.2. Step 2: Create the LLM Prompt

The next step involves crafting a specific prompt for the LLM. Here is an example of such a template:

> You are an expert software developer that specializes in web scraping. I have HTML content saved in a file called code.html that I need to parse. Here’s a sample of the HTML structure:
>
> [INSERT YOUR HTML SAMPLE HERE]
>
> Write Python code using BeautifulSoup that:
>
> 1. Reads the HTML content from ’code.html’
> 2. Extracts all product titles, prices, authors, and ratings
> 3. Returns the data as a list of dictionaries
> 4. Handles missing data gracefully
> 5. Saves the results to a JSON file
>
> Make sure that the code is complete and runnable.

You might naturally need to refine your prompt based on the LLM’s initial output if it does not meet all the requirements.

#### B.2.3. Example LLM Output

Here is an example of the code generated by an LLM from the above prompt:

```python
import json
from bs4 import BeautifulSoup
from typing import List, Dict
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_products_from_file(filename: str = 'code.html') -> List[Dict[str, str]]:
    """
    Parse product information from HTML file.

    Args:
        filename (str): Path to HTML file containing product data
    Returns:
        List[Dict[str, str]]: A list of dictionaries containing product
            information
    """
    try:
        # Read HTML content from file
        with open(filename, 'r', encoding='utf-8') as file:
            html_content = file.read()

        # Parse the HTML content
        soup = BeautifulSoup(html_content, 'html.parser')

        # Find all product items
        product_items = soup.find_all('div', class_='product-item')

        # Extract product information
        products = []
        for item in product_items:
            product = {}

            # Extract title
            title_elem = item.find('h3', class_='product-title')
            product['title'] = title_elem.text.strip() if title_elem else 'N/A'

            # Extract price
            price_elem = item.find('span', class_='price')
            product['price'] = price_elem.text.strip() if price_elem else 'N/A'

            # Extract author
            author_elem = item.find('div', class_='author')
            product['author'] = author_elem.text.strip() if author_elem else 'N/A'

            # Extract rating
            rating_elem = item.find('div', class_='rating')
            product['rating'] = rating_elem.text.strip() if rating_elem else 'N/A'

            products.append(product)

        return products

    except FileNotFoundError:
        logger.error(f"File '{filename}' not found")
        return []
    except Exception as e:
        logger.error(f"An error occurred while parsing: {e}")
        return []


def print_products(products: List[Dict[str, str]]) -> None:
    """
    Print products in a readable format.

    Args:
        products (List[Dict[str, str]]): List of product dictionaries
    """
    if not products:
        print("No products found.")
        return
    print(f"\nFound {len(products)} product(s):\n")
    print("-" * 80)

    for i, product in enumerate(products, 1):
        print(f"Product {i}:")
        print(f"  Title:  {product.get('title', 'N/A')}")
        print(f"  Price:  {product.get('price', 'N/A')}")
        print(f"  Author: {product.get('author', 'N/A')}")
        print(f"  Rating: {product.get('rating', 'N/A')}")
        print("-" * 80)


def save_to_json(products: List[Dict[str, str]], output_filename: str = 'products.json') -> None:
    """
    Save products to a JSON file.

    Args:
        products (List[Dict[str, str]]): List of product dictionaries
        output_filename (str): Output filename (default: 'products.json')
    """
    try:
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(products, f, indent=2, ensure_ascii=False)
        print(f"\nData saved to {output_filename}")
    except Exception as e:
        print(f"Error saving to JSON: {e}")


def main():
    """Main function to run the parser."""
    print("Parsing products from code.html...")

    # Parse products from HTML file
    products = parse_products_from_file('code.html')

    # Print results
    print_products(products)

    # Save to JSON
    if products:
        save_to_json(products)

    # Return the products list
    return products


if __name__ == "__main__":
    # Run the main parser
    main()
```

**Listing 4:** Python web parser code

#### B.2.4. Step 3: Testing and Running the Code

1. Save the generated code as `bookstore_parser.py`

2. Create and activate a virtual environment:

   **For macOS/Linux:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

   **For Windows:**

   ```bat
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install BeautifulSoup in the virtual environment:

   ```bash
   pip install beautifulsoup4
   ```

4. Make sure that your HTML content is saved in `code.html` in the same directory

5. Run the script:

   ```bash
   python bookstore_parser.py
   ```

#### B.2.5. Step 4: Validation and Troubleshooting

**To verify that the parser works correctly, one can do the following:**

1. **Check the output format:** Ensure that data is extracted correctly

2. **Test with different HTML samples:** Update `code.html` with different pages to confirm the consistency of the output

3. **Handle missing elements:** Verify that the code does not crash when presented with incomplete data

**Common issues and fixes:**

$$
\begin{array}{ll}
\hline
\textbf{Problem} & \textbf{Solution} \\
\hline
\text{Empty results} & \text{Check if CSS selectors match actual HTML in code.html} \\
\text{Incomplete data} & \text{Add more robust error handling in the parsing logic} \\
\text{Site structure changes} & \text{Update the HTML sample and regenerate the parsing code} \\
\hline
\end{array}
$$

**Table 6** Examples of common issues and solutions

## Appendix C: Technical Implementation of Method 2

### C.1. Prerequisites

Before starting, ensure that you have the following:

- Python 3.7 or higher installed

- Basic familiarity with command line/terminal

- Access to an LLM API (we will use OpenRouter in this example)

- HTML content saved in a file called `code.html`

### C.2. Step-by-Step Implementation

#### C.2.1. Step 1: Prepare Your HTML Sample and Extraction Prompt

As in Method 1, we assume that you have HTML content from your target website saved in `code.html`. Additionally, create a file called `prompt.txt` that contains your natural language instructions to specify the data fields you wish to extract.

Example `prompt.txt`:

```text
You are an expert at extracting structured data from HTML content.

Your task is to extract the specified information from the HTML content provided below.

Instructions:
- Extract data only from the primary content that is the main subject of this page
- Ignore secondary content such as:
  - Related/similar item suggestions
  - Sidebar recommendations
  - Navigation elements
  - Footer/header information
  - Advertisement sections
  - "You might also like" sections
- Focus on the content that represents the core purpose of this specific page
- Ensure all extracted information is accurate and matches exactly what appears in the HTML
- If a required field is not present or clearly identifiable, mark it as null or empty

Review the HTML structure carefully to identify the primary content before extracting data.

For each item, extract the following fields:
-xx
-xx
-xx
-xx
-xx
...

Return the data in JSON format.
```

**Listing 5:** Sample extraction prompt

#### C.2.2. Step 1.5: Programmatically Obtaining HTML Content

While this tutorial assumes that you have HTML content saved in `code.html`, here is an example of how to programmatically fetch HTML from a website using a web scraping API. The code may not work for all websites due to various protection mechanisms, but it demonstrates the typical approach for retrieving HTML content programmatically. Alternatively, one could use direct HTTP requests with libraries like requests or browser automation tools like Selenium for more complex scenarios requiring JavaScript execution.

```python
# export SCRAPINGBEE_API_KEY=your_api_key_here

import requests
import argparse
import os

def scrape_url(url, api_key):
    """Scrape HTML from a URL using ScrapingBee API"""

    # ScrapingBee API endpoint
    api_url = 'https://app.scrapingbee.com/api/v1/'

    # Parameters for the API request
    params = {
        'api_key': api_key,
        'url': url
    }

    # Make the request
    response = requests.get(api_url, params=params)

    # Check if request was successful
    if response.status_code == 200:
        return response.text
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Scrape HTML using ScrapingBee API')
    parser.add_argument('url', help='URL to scrape')

    args = parser.parse_args()

    # Get API key from environment variable
    api_key = os.getenv('SCRAPINGBEE_API_KEY')
    if not api_key:
        print("Error: SCRAPINGBEE_API_KEY environment variable not set")
        return

    # Scrape the URL
    html_content = scrape_url(args.url, api_key)

    if html_content:
        # Save HTML to file
        with open('code.html', 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"HTML content saved to code.html")
    else:
        print("Failed to retrieve HTML content")

if __name__ == "__main__":
    main()
```

**Listing 6:** Fetching HTML content via an API

Note: Many web scraping APIs handle infrastructure concerns such as proxy rotation, CAPTCHA solving, and browser fingerprinting automatically.

#### C.2.3. Step 2: The LLM Extraction Script

The core of this method is a script (`llm_extractor.py`) that cleans the raw HTML and passes the result to an LLM for extraction. The complete, runnable source is available in our repository at <https://github.com/genai-data-scraping/genai-data-scraping/tree/review>. Here we summarize its structure so that the customization guidance in Step 5 can be followed without reproducing the full listing.

The script is organized around four components:

- `is_likely_boilerplate(tag)` flags elements that are almost certainly non-content (advertisements, cookie banners, social-sharing widgets, and high-link-density navigation blocks) using a set of high-confidence keyword patterns and a link-density heuristic.

- `calculate_content_score(tag)` assigns each element a score in $[0, 1]$ from a weighted combination of text length, paragraph density, link ratio, semantic tags, and list quality.

- `clean_html_for_llm(...)` drives the cleaning pass: it strips scripts, styles, and comments; removes low-scoring boilerplate (subject to the `min_content_score` threshold and the `preserve_classes`/`preserve_ids` allowlists); prunes empty elements and non-essential attributes; and converts the surviving markup to compact Markdown.

- `extract_with_llm(cleaned_content, prompt)` sends the cleaned content together with the user prompt to the LLM (here, `meta-llama/llama-3.1-8b-instruct` via OpenRouter, at temperature `0.1`) and returns the structured response.

A `main()` routine wires these together: it reads `prompt.txt`, cleans `code.html`, writes the cleaned text to `cleaned_content.md` for inspection, and prints the LLM’s extraction.

#### C.2.4. Step 3: Testing and Running the Code

1. Create and activate a virtual environment:

   **For macOS/Linux:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

   **For Windows:**

   ```bat
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install the required dependencies:

   ```bash
   pip install beautifulsoup4 html2text requests
   ```

3. Set your OpenRouter API key:

   ```bash
   export OPENROUTER_API_KEY='your-openrouter-api-key'
   ```

4. Update `prompt.txt` with your required data fields and extraction instructions

5. Ensure that your HTML content is in `code.html`

6. Run the script:

   ```bash
   python llm_extractor.py
   ```

#### C.2.5. Step 4: Understanding the Output

The script will do the following:

1. Clean your HTML and show size reduction statistics

2. Save the cleaned content to `cleaned_content.md` for inspection

3. Send the cleaned content to the LLM with your extraction prompt

4. Display the results on the console

#### C.2.6. Step 5: Customization and Optimization

This HTML cleaning and LLM extraction pipeline is initially fine-tuned to work effectively on the websites in our benchmark. For optimal performance on other sites or for different extraction goals, you will need to adapt the code.

Here’s a guide on what parts of the code to fine-tune to best suit your needs:

1. **Adjust the Extraction Prompt (**`prompt.txt`**):** The most direct way to control what information is extracted is by modifying the `prompt.txt` file.

   - **Specificity is Key:** Be as precise as possible about the data fields you want to extract (e.g., "Product Name", "Price (with currency)", "Job Title", "Vehicle Make and Model").

   - **Handle Missing Data:** You can instruct the LLM on how to handle information that might not be present (e.g., "If a field is not found, use a null value.").

2. **Modify Cleaning Aggressiveness** (in the `main` function): The `clean_html_for_llm` function accepts parameters that control how aggressively HTML elements are removed.

   - `min_content_score`: This float value (between 0.0 and 1.0) acts as a threshold for removing elements identified as potential boilerplate.

      - A **higher** `min_content_score` (e.g., `0.5` to `0.7`) means more aggressive removal of content from boilerplate sections.

      - A **lower** `min_content_score` (e.g., `0.1` to `0.3`) is more permissive. Inspect `cleaned_content.md` to observe the effects.

   - The function now only removes high-confidence boilerplate patterns (advertisements, cookie banners, social sharing buttons, etc.) to maintain content quality while reducing noise.

3. **Preserve Specific Content** (`preserve_classes`, `preserve_ids` in the `main` function): This is often the most critical fine-tuning step for accurate extraction.

   - `preserve_classes`: A Python `Set` of CSS class names. Elements with these classes are always preserved.

   - `preserve_ids`: A Python `Set` of HTML element IDs. Elements with these IDs are always preserved.

   - **How to Find These:** Use your browser’s "Inspect Element" feature on the content you want to keep. Add the unique class names or IDs of parent elements that contain the target information. This is an iterative process.

   - **Examples for amazon.com, cars.com, and upwork.com (already included):** Add classes like `’product’`, `’job-details’`, `’listing-details’` and IDs like `’productTitle’`, `’main-content’`, `’vehicle-overview’`.

4. **Change the LLM Model** (in the `extract_with_llm` function): Replace "meta-llama/llama-3.1-8b-instruct" with any other model identifier available on OpenRouter.

5. **Adjust the LLM Temperature** (in the `extract_with_llm` function): The `temperature` parameter (currently `0.1`) controls the randomness of the LLM’s output. Lower values (`0.0` to `0.2`) are generally preferred for consistent, accurate structured data extraction.

6. **Refine Content Scoring and Boilerplate Rules** (in the `calculate_content_score` and the `is_likely_boilerplate` functions): If the default rules are not working for a specific website, you can modify these functions:

   - `calculate_content_score`**:** Adjust the weights of different factors (e.g., `text_length`, `paragraph_density`) to prioritize certain characteristics based on your target sites’ content structure.

   - `is_likely_boilerplate`**:** Add or remove keywords from the `high_confidence_patterns` set. Adjust thresholds for link density or add new rules specific to your target sites’ boilerplate.

By systematically adjusting these parameters and carefully reviewing the `cleaned_content.md` file, you can adapt this pipeline to extract information from a wide variety of web pages efficiently.

## Appendix D: Technical Implementation of Method 3

### D.1. Prerequisites

Before starting, ensure that you have:

- Python 3.7 or higher installed

- Basic familiarity with command line/terminal

- Access to LLM APIs with vision-enabled (we use OpenRouter for this example)

- Screenshot images saved in a folder called `scraped_photos/`

### D.2. Step-by-Step Implementation

#### D.2.1. Step 1: Prepare Your Screenshots and Extraction Prompt

This method assumes that you already have captured screenshots of your target websites and saved them in a folder called `scraped_photos/` (we will discuss a way to programmatically capture the screenshots below). These screenshots represent different portions of the same product page (e.g., top section with title and price, middle section with the description, bottom section with the reviews).

Create a file called `prompt.txt` that contains your natural language instructions for which data fields you want to extract from the screenshots.

Example of `prompt.txt`:

```text
You are an expert in extracting structured information from web page screenshots. Below are screenshots from an online webpage that contain information across different sections.

Required data fields:
- xx
- xx
- xx
- xx
- xx
...

Analyze all screenshots carefully and extract data only from the primary content that is the main subject of this page.

Instructions:
1. Extract only information that is explicitly present in the screenshots
2. Ensure all extracted data accurately reflects what is shown in the screenshots
3. Return the data in a single JSON format
```

**Listing 7:** Sample extraction prompt for multi-part screenshots

#### D.2.2. Step 1.5: Programmatically Capturing Screenshots

While this tutorial assumes that you have screenshots saved in `scraped_photos/`, here is how to programmatically capture the screenshots using Selenium:

```python
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import os
import time
import argparse
from typing import List

def capture_screenshots_with_selenium(url: str,
                                     output_folder: str = "scraped_photos") -> List[str]:
    """
    Capture screenshots at different scroll positions using Selenium.
    This provides direct control over the browser for complex scenarios.
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Configure Chrome options
    chrome_options = Options()
    chrome_options.add_argument('--headless')  # Run in background
    chrome_options.add_argument('--no-sandbox')
    chrome_options.add_argument('--disable-dev-shm-usage')
    chrome_options.add_argument('--window-size=3024,1714')

    # Initialize the driver
    driver = webdriver.Chrome(options=chrome_options)
    screenshots = []

    try:
        # Navigate to the URL
        driver.get(url)

        # Wait for page to load
        time.sleep(3)

        # Get total page height
        total_height = driver.execute_script(
            "return document.body.scrollHeight"
        )

        # Define scroll positions
        viewport_height = 1080
        scroll_positions = range(0, total_height, viewport_height)

        # Capture screenshots at different scroll positions
        for i, scroll_y in enumerate(scroll_positions[:4]):  # Limit to 4 screenshots
            # Scroll to position
            driver.execute_script(f"window.scrollTo(0, {scroll_y});")
            time.sleep(1)  # Wait for content to stabilize

            # Capture screenshot
            filename = f"{output_folder}/screenshot_{i+1:03d}.png"
            driver.save_screenshot(filename)
            screenshots.append(filename)
            print(f"Saved screenshot {i+1} at scroll position {scroll_y}px")

    finally:
        driver.quit()

    return screenshots

def main():
    parser = argparse.ArgumentParser(description='Capture screenshots from a webpage using Selenium')
    parser.add_argument('url', help='URL to capture screenshots from')
    parser.add_argument('--output-folder', default='scraped_photos',
                       help='Output folder for screenshots (default: scraped_photos)')

    args = parser.parse_args()

    captured_files = capture_screenshots_with_selenium(args.url, args.output_folder)
    print(f"Captured {len(captured_files)} screenshots")

if __name__ == "__main__":
    main()
```

**Listing 8:** Capturing screenshots with Selenium

Note: Install Selenium with “`pip install selenium`”.

#### D.2.3. Step 2: Create the Complete Vision Extraction Script

Save the following code as `vision_extractor.py`:

```python
import requests
import json
import base64
import os
from pathlib import Path
from typing import Dict, List

def prepare_images(folder_path: str) -> List[Dict]:
    """Prepare all images for API call."""
    print(f"Preparing images...")

    image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp'}
    image_files = sorted([f for f in Path(folder_path).iterdir()
                         if f.suffix.lower() in image_extensions])

    content_list = []
    for image_file in image_files:
        try:
            with open(image_file, "rb") as f:
                base64_image = base64.b64encode(f.read()).decode('utf-8')
            content_list.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            })
        except Exception:
            continue

    print(f"Found {len(content_list)} images")
    return content_list

def extract_from_screenshots(folder_path: str, prompt: str, api_key: str) -> Dict:
    """Extract data from all screenshots."""
    image_content = prepare_images(folder_path)

    if not image_content:
        return {"error": "No valid images found"}

    print("Calling API...")
    message_content = [{
        "type": "text",
        "text": f"{prompt}\n\nAnalyzing {len(image_content)} screenshots of the same product page."
    }]
    message_content.extend(image_content)

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "mistralai/mistral-small-3.2-24b-instruct",
            "messages": [{"role": "user", "content": message_content}]
        }
    )

    if response.status_code != 200:
        return {"error": f"API failed: {response.status_code}"}
    api_response = response.json()
    if 'error' in api_response:
        return {"error": api_response['error']}

    print("Processing response...")
    content = api_response['choices'][0]['message']['content']

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        import re
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        return {"raw_response": content}

def main():
    """Main execution."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: Set OPENROUTER_API_KEY environment variable")
        return

    prompt_file = "prompt.txt"

    if Path(prompt_file).exists():
        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt = f.read().strip()
    else:
        print("Error: prompt.txt file not found")
        return

    result = extract_from_screenshots("scraped_photos", prompt, api_key)

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
```

**Listing 9:** Complete vision extraction script with batch processing

#### D.2.4. Step 3: Testing and Running the Code

1. Create and activate a virtual environment:

   **For macOS/Linux:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

   **For Windows:**

   ```bat
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install the required dependencies:

   ```bash
   pip install requests pillow
   ```

3. Set your OpenRouter API key:

   ```bash
   export OPENROUTER_API_KEY='your-openrouter-api-key'
   ```

4. Create the screenshots folder and add your images:

   ```bash
   mkdir scraped_photos
   # Add your screenshot images to this folder
   # Name them sequentially: screenshot_001.png, screenshot_002.png, etc.
   ```

5. Update `prompt.txt` with your required data fields and extraction instructions

6. Run the script:

   ```bash
   python vision_extractor.py
   ```

#### D.2.5. Step 4: Understanding the Output

The script will do the following:

1. Load all the images from the `scraped_photos/` folder

2. Send all the images in a single API request

3. Extract the combined information from all the screenshots

4. Display the extracted information on the console

#### D.2.6. Step 5: Customization and Best Practices

Tips for capturing effective screenshots:

1. **Overlap content:** Include some overlap between the screenshots to help the AI understand continuity

2. **Capture key sections:** Ensure that the critical information is clearly visible

[^1]: Retrieval-Augmented Generation (RAG) is a technique that enhances LLM responses by first retrieving relevant external documents or data and conditioning the model’s output on that retrieved context.

[^2]: <https://pypi.org/project/requests/>

[^3]: <https://pypi.org/project/beautifulsoup4/>

[^4]: XPath (XML Path Language) is a query language for navigating and selecting elements within an HTML or XML document using a path-like syntax to locate specific nodes in the document tree.

[^5]: <https://pypi.org/project/selenium/>

[^6]: <https://pypi.org/project/playwright/>

[^7]: <https://pypi.org/project/Scrapy/>

[^8]: While traditional scraping may use API services (e.g., ScrapeOps, ScraperAPI, and Bright Data) for infrastructure needs like proxy rotation, we refer here specifically to the absence of per-query charges for LLM processing, which is a key cost component in the AI-powered methods discussed later.

[^9]: Browser fingerprinting is a tracking technique that identifies automated or non-human sessions by collecting and analyzing browser attributes such as installed plugins, screen resolution, font rendering, and timing patterns.

[^10]: The Document Object Model (DOM) is a programming interface that represents a web page as a structured tree of objects. This allows programs to dynamically access and manipulate the page’s content, structure, and styling.

[^11]: A CAPTCHA is a digital security test designed to determine whether an online user is a real human or an automated bot. The acronym stands for Completely Automated Public Turing test to tell Computers and Humans Apart.

[^12]: Data scraping can raise complex legal and ethical issues. The legality of scraping depends on various factors, including the nature of the data, how it is accessed, the website’s terms of service, applicable intellectual property laws, privacy regulations, and jurisdiction-specific legal standards. This article presents different AI-based methods for data scraping and does not discuss the important legal aspects that should be carefully respected.

[^13]: We tested several web-enabled LLMs, including Perplexity and exa.ai, and found ChatGPT’s web search capabilities to be the most reliable for this task.

[^14]: This pattern, namely the fact that the UI delivers more reliable results than the API for certain tasks, is supported by anecdotal evidence and online discussions. For example, a product leader at OpenAI mentioned via a social media post the current limitations of the web search API relative to the UI (<https://x.com/ndurner/status/1912382651182260336?s=48>).

[^15]: SWE-bench is a benchmark evaluating LLMs on real-world software engineering tasks by measuring their ability to resolve GitHub issues via automated tests. SWE-bench Verified is a curated 500-problem subset validated for clarity; SWE-bench Pro is a harder variant designed to differentiate frontier models.

[^16]: Different LLMs were selected based on the specific requirements for each task: Claude Sonnet 4.6 for code generation, Llama 3.1 8B Instruct for HTML processing (cost-effective despite lacking vision capabilities), and Mistral Small 3.2 24B for vision analysis.
