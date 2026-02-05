import vertexai
import os
from google.cloud import bigquery
from vertexai.generative_models import GenerativeModel, Part
from fastapi import  HTTPException, UploadFile
from vertexai.language_models import TextEmbeddingModel
import requests
from dotenv import load_dotenv
load_dotenv()

upload_folder = os.environ["UPLOAD_FOLDER"]

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"serverKey.json"

dataset_id = os.environ["DATASET_ID"]
table_id = os.environ["TABLE_ID"]
model_id = os.environ["MODEL_ID"]


def predict_answer_from_the_model(content, gne_model):
    try:

        model = GenerativeModel(gne_model)
        responses = model.generate_content(
            content,
            generation_config={
                "max_output_tokens": 1024,
                "temperature": 0,
                "top_p": 1
            },
            stream=True,
        )

        result = ""
        for response in responses:
            try:
                result += response.text
            except:
                pass
        return result
    except Exception as e:
        return "Error in response generation"


def process_similar_data(similar_result, query, gen_model):
    combined_chunk = ""
    page_numbers = []
    image_urls = []
    for i in similar_result:
        combined_chunk += i['chunk']+"\n"
        page_numbers.append(i['page_number'])
        image_urls .append(i['image_url'])
        print(i['distance'])
    prompt = f'''Question to Answer: {query}\n\n Context from uploaded documents:\n{combined_chunk}\n\nAlways 
            maintain a friendly tone in your responses and focus on delivering clear, concise, and relevant 
            information.\n'''

    main_answer = predict_answer_from_the_model(prompt, gen_model)
    return {"answer": main_answer, "page_numbers": page_numbers, "image_urls": image_urls}


def similar_search_with_filetype(question, filename):
    bigquery_client = bigquery.Client()

    # Designing the Query based on the data present in Bigquery
    sql_query = f"""CREATE TEMPORARY TABLE filteredTable AS
    select * from `{dataset_id}.{table_id}` where file_name = '{filename}';
    SELECT query.query, base.file_name, base.chunk, base.page_number, base.image_url, distance
    FROM VECTOR_SEARCH(
      TABLE filteredTable, 'embeddings',
      (
      SELECT ml_generate_embedding_result, content AS query
      FROM ML.GENERATE_EMBEDDING(
      MODEL `{dataset_id}.{model_id}`,
      (SELECT '{question}' AS content))
      ),
      top_k => 5, distance_type => 'COSINE'); 
      """

    query_job = bigquery_client.query(sql_query)
    query_result = list(query_job.result())

    main_result = [dict(row) for row in query_result]

    return main_result


def generate_embeddings_for_question(question):
    try:
        embedding_model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        embedding = embedding_model.get_embeddings([question])[0].values
        return {"embeddings": embedding, "question": question}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))