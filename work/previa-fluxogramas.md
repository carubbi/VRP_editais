## 1. Discovery and Acquisition

One run per day · 42-day inclusion window + 72-hour follow-up. Verification and acquisition run separately for each branch.

```mermaid
flowchart LR
    sources["<b>Sources</b><br/>CNPq · CAPES · RS · TWAS"]

    subgraph automation["Automated Processing"]
        scrape["<b>Direct Scraping</b><br/>Scan official portals"]
        search["<b>Web Search</b><br/>OpenAI queries by domain"]
        verify["<b>Publication Verification</b><br/>Confirm the official notice"]
        acquire["<b>PDF Acquisition</b><br/>Download applicable PDFs"]
        compare["<b>Comparison</b><br/>Compute evaluation metrics"]
        scrape --> verify
        search --> verify
        verify --> acquire
        acquire --> compare
    end

    subgraph curation["Human Curation"]
        inventory["<b>Gold Standard</b><br/>Verify notices, dates, PDFs"]
    end

    sources --> scrape
    sources --> search
    sources --> inventory
    inventory --> compare

    classDef scrapeStep fill:#eee9fa,stroke:#9a86c4
    classDef searchStep fill:#e5f2fb,stroke:#719cba
    class scrape scrapeStep
    class search searchStep
    style automation fill:#f6f7f9,stroke:#d9dce1
    style curation fill:#f6f7f9,stroke:#d9dce1
```

## 2. Extraction

Both branches use the same model, prompt, and JSON schema. Each branch produces its own JSON output.

```mermaid
flowchart LR
    corpus["<b>Funding Calls</b><br/>12 frozen versions"]

    subgraph automation["Automated Processing"]
        prepare["<b>Document Preparation</b><br/>Text + OCR"]

        subgraph rag["RAG Branch"]
            chunk["<b>PDF Division in Chunks</b><br/>Split by structure"]
            embed["<b>Embedding Generation</b><br/>Encode chunks as vectors"]
            retrieve["<b>Vector Retrieval</b><br/>Chunks per field"]
            chunk --> embed --> retrieve
        end

        subgraph full["Full-Text Branch"]
            fullText["<b>Full Text</b><br/>Text in order"]
        end

        llm["<b>LLM Processing</b><br/>Run the shared prompt"]
        extract["<b>Information Extraction</b><br/>Write JSON with evidence"]
        compare["<b>Comparison</b><br/>Compute evaluation metrics"]
        prepare --> chunk
        prepare --> fullText
        retrieve --> llm
        fullText --> llm
        llm --> extract --> compare
    end

    subgraph curation["Human Curation"]
        gold["<b>Gold Standard</b><br/>Fields + evidence in JSON"]
    end

    corpus --> prepare
    corpus --> gold
    gold --> compare

    classDef ragStep fill:#eee9fa,stroke:#9a86c4
    classDef fullTextStep fill:#e5f2fb,stroke:#719cba
    class chunk,embed,retrieve ragStep
    class fullText fullTextStep
    style automation fill:#f6f7f9,stroke:#d9dce1
    style curation fill:#f6f7f9,stroke:#d9dce1
```
