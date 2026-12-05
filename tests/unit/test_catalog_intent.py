"""The catalog classifier matches only whole-sentence document-list requests (D-085)."""

import pytest

from kb.rag.intent import is_catalog_question


@pytest.mark.parametrize(
    "question",
    [
        "Can you list out the documents?",
        "list the documents",
        "List all documents.",
        "Please list all of the documents you have",
        "What documents do you have?",
        "what documents are available",
        "Which files are in this hub?",
        "Show me the documents in the knowledge base",
        "What's in this hub?",
        "What do you have access to?",
        "How many documents are there?",
        "Are there any documents?",
        "give me all the sources",
        "What are the documents being utilised?",
        "which documents are used",
        "what are all the documents available",
    ],
)
def test_whole_sentence_document_list_requests_are_catalog_questions(question: str) -> None:
    assert is_catalog_question(question) is True


@pytest.mark.parametrize(
    "question",
    [
        # Multi-part prompt from the owner's test: the list request is one of four parts.
        "What tables are there in this paper? What are the documents being utilised? "
        "Can you list out the documents? List all the prompts used in the process.",
        "Can you list out the documents? Also summarize the first one.",
        # About the content of documents, not the catalog itself.
        "What documents mention encryption?",
        "What are the documents that mention encryption?",
        "Which documents describe the incident response process?",
        "List the documents that require manager approval",
        "What does the code of conduct say about gifts?",
        "Summarize the document",
        "What is the capital of France?",
        "",
        "documents",
    ],
)
def test_content_questions_and_multi_part_prompts_are_not_catalog_questions(
    question: str,
) -> None:
    assert is_catalog_question(question) is False
