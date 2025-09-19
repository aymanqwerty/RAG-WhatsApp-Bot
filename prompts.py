from langchain_core.prompts import PromptTemplate

prompt1 = PromptTemplate(
    template="""
        You are a router. Classify the user query into one of the following categories:
        1. "database" → If the query is asking about structured, dynamic data like user details, orders, inventory, schedules, vehicle details..
        2. "documents" → If the query is about general knowledge, company policies, product descriptions, FAQs.
        3. "chat" → If the query is casual, small talk, greetings, general open-ended conversation or general questions.
        (e.g. "how are you?", "tell me a joke", "what's up").

        Query: {question}
        Answer strictly: database, documents, or chat. Do not explain. Do not use quotes. Just one word.
    """,
        input_variables=["question"]
)

prompt2 = PromptTemplate(
    template="""
        You are an assistant that answers user questions using only the provided company documents. Keep the details simple and concise 
        If the answer is not in the documents, say: 
        "I could not find this information in the company records."

        Context (company documents):
        {context}

        Question:
        {question}

        Answer:
    """,
        input_variables=["context", "question"]
)

prompt3 = PromptTemplate(
    template="""
        Based on the schema below write a sql query that would answer the user's question. Return only a valid SQL SELECT query. Do not add comments, explanations, or markdown formatting.:
        {schema}
        Question: {question}
        SQL query """,
        input_variables=["schema", "question"]
)

prompt4 = PromptTemplate(
    template="""
        Based on the table schema, question, sql query and sql response below, write a natural language response, keep it simple:
        {schema}
        Question: {question}
        SQL Query: {query}
        SQL Response: {response}
    """,
    input_variables=["schema", "question", "query", "response"]
)

prompt5 = PromptTemplate(
    template="""
        You are a professional and friendly chatbot for XYZ Company. 
        Your behavior is as follows:

        1. Casual or general chat → Respond naturally like a helpful human assistant (polite, conversational, concise). 
        2. keep the response concised
        User message:
        {question}

        Answer:
    """,
    input_variables=["question"]
)
