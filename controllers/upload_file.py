import os
import fitz
from google.cloud import bigquery
from fastapi import UploadFile, HTTPException
from google.cloud import storage, documentai
from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import InternalServerError, RetryError
from vertexai.language_models import TextEmbeddingModel
from typing import List, Dict
from dotenv import load_dotenv
import logging
from concurrent.futures import ThreadPoolExecutor

# Load environment variables
load_dotenv()

BUCKET_NAME = os.environ["BUCKET_NAME"]

upload_folder = os.environ["UPLOAD_FOLDER"]
training_folder = os.environ["TRAINING_FOLDER"]
dataset_id = os.environ["DATASET_ID"]
table_id = os.environ["TABLE_ID"]
# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# Global Storage Client
storage_client = storage.Client()
# os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"key.json"
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"serverKey.json"


def insert_embedding_async(chunk, embedding, filename, page_number, image_url):
    bigquery_client = bigquery.Client()

    insert_query = f"""
        INSERT INTO `{dataset_id}.{table_id}` (file_name, chunk, page_number, embeddings, image_url)
        VALUES (@file_name, @chunk, @page_number, @embeddings, @image_url)
        """

    # Create an ArrayQueryParameter for embeddings (ensure it’s an array of FLOAT64)
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("file_name", "STRING", filename),
            bigquery.ScalarQueryParameter("chunk", "STRING", chunk),
            bigquery.ScalarQueryParameter("page_number", "INTEGER", page_number),
            # Use ArrayQueryParameter to insert embeddings as an ARRAY<FLOAT64>
            bigquery.ArrayQueryParameter("embeddings", "FLOAT64", embedding),
            bigquery.ScalarQueryParameter("image_url", "STRING", image_url),
        ]
    )

    # Execute the insert query
    query_job = bigquery_client.query(insert_query, job_config=job_config)
    query_job.result()  # Wait for the query to complete

    logger.info(f"Embeddings inserted into BigQuery for file: {filename}, page: {page_number}, image_url: {image_url}")
    return f"successfully inserted {filename} of {page_number} chunk in bigquery"


def generate_and_insert_embedding_async(embedding_model, chunk: str, filename: str, page_number: int, image_url: str):
    try:
        # Generate embedding
        try:
            embedding = embedding_model.get_embeddings([chunk])[0].values
            # Insert embedding into Qdrant
            success = insert_embedding_async(chunk, embedding, filename, page_number, image_url)
        except Exception as e:
            print(e)
            pass
        if not success:
            print(f"Failed to insert embedding for page {page_number}")

    except Exception as e:
        print(f"Error generating or inserting embedding for page {page_number}: {e}")


def process_chunks_async(chunks: Dict[int, str], image_urls: List[str], filename: str):
    """
    Processes all chunks concurrently with associated image URLs using ThreadPoolExecutor.
    """
    embedding_model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    try:
        with ThreadPoolExecutor() as executor:
            # Creating a list of tasks to be executed concurrently
            futures = [
                executor.submit(
                    generate_and_insert_embedding_async,
                    embedding_model,
                    chunk,
                    filename,
                    page_number,
                    image_urls[page_number - 1]
                )
                for page_number, chunk in chunks.items()
            ]

            # Wait for all futures to complete
            for future in futures:
                # Optional: You can handle the result of each future here
                future.result()  # This will raise an exception if any occurred
    except Exception as e:
        print(e)
    return "Successfully inserted embeddings"

# def chunk_embed_insert(text: str, filename: str, page_number: int, image_url: str, chunk_size: int = 2000, overlap: int = 200):
#     """
#     Splits text into chunks, generates embeddings, and inserts into BigQuery.
    
#     Args:
#     - text (str): Full text from a page.
#     - filename (str): Name of the PDF file.
#     - page_number (int): Page number of the text.
#     - image_url (str): URL of the extracted page image.
#     - chunk_size (int): Maximum size of each chunk (default 2000 characters).
#     - overlap (int): Overlapping size between chunks for better context (default 200).
    
#     Returns:
#     - str: Success message.
#     """
#     embedding_model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")

#     # Step 1: Split text into chunks
#     chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]

#     # Step 2: Process each chunk
#     for chunk in chunks:
#         try:
#             # Generate embedding
#             embedding = embedding_model.get_embeddings([chunk])[0].values

#             # Insert into BigQuery
#             insert_embedding_async(chunk, embedding, filename, page_number, image_url)

#             logger.info(f"Inserted chunk from {filename}, page {page_number} into BigQuery.")
#         except Exception as e:
#             logger.error(f"Error processing chunk for {filename}, page {page_number}: {e}")

#     return f"Successfully inserted chunks for {filename}, page {page_number}"


def upload_to_gcs(bucket_name: str, file: UploadFile) -> str:
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    unique_file_name = f"{upload_folder}/{file.filename}"
    blob = bucket.blob(unique_file_name)
    blob.upload_from_file(file.file, content_type=file.content_type)
    return f"gs://{BUCKET_NAME}/{unique_file_name}"


def batch_process_documents(project_id, location, processor_id, gcs_input_uri, input_mime_type, processor_version_id,
                            output_bucket, timeout):
    """
    Handles the Document AI batch processing, including initiating the process and fetching metadata.
    """
    try:
        # Initialize Document AI client
        opts = ClientOptions(api_endpoint=f"{location}-documentai.googleapis.com")
        client = documentai.DocumentProcessorServiceClient(client_options=opts)

        # Configure input source
        gcs_document = documentai.GcsDocument(gcs_uri=gcs_input_uri, mime_type=input_mime_type)
        gcs_documents = documentai.GcsDocuments(documents=[gcs_document])
        input_config = documentai.BatchDocumentsInputConfig(gcs_documents=gcs_documents)

        # Build processor name
        if processor_version_id:
            name = client.processor_version_path(project_id, location, processor_id, processor_version_id)
        else:
            name = client.processor_path(project_id, location, processor_id)

        # Build batch process request
        batch_request = {
            "name": name,
            "input_documents": input_config,
            "document_output_config": documentai.DocumentOutputConfig(
                gcs_output_config=documentai.DocumentOutputConfig.GcsOutputConfig(gcs_uri=output_bucket)
            )
        }

        # Start the batch process
        operation = client.batch_process_documents(batch_request)
        print(f"Waiting for operation {operation.operation.name} to complete...")
        operation.result(timeout=timeout)

        # Get operation metadata
        metadata = documentai.BatchProcessMetadata(operation.metadata)
        if metadata.state != documentai.BatchProcessMetadata.State.SUCCEEDED:
            raise ValueError(f"Batch Process Failed: {metadata.state_message}")

        # Extract destination path
        destination_path = metadata.individual_process_statuses[0].output_gcs_destination

        return destination_path

    except (RetryError, InternalServerError) as e:
        raise HTTPException(status_code=500, detail=f"Error during batch processing: {e}")
    except ValueError as ve:
        raise HTTPException(status_code=500, detail=str(ve))


def download_pdf_from_gcs(gcs_url: str):
    bucket_name, blob_name = gcs_url.replace("gs://", "").split("/", 1)
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    path = blob_name.split("/")
    blob_name = path[-1]
    print("blob_name----------------->", blob_name)
    return blob.download_as_bytes(), blob_name


def upload_blob(bucket_name: str, data: bytes, blob_name: str):

    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.upload_from_string(data, content_type="image/png")
    return f"https://storage.cloud.google.com/{bucket_name}/{blob_name}"


def pdf_to_images(pdf_file_bytes, file_name, dpi=300):

    image_urls = []

    with fitz.open(stream=pdf_file_bytes, filetype='pdf') as doc:
        for page_number in range(len(doc)):
            page = doc.load_page(page_number)
            matrix = fitz.Matrix(dpi / 72, dpi / 72)  # Scale matrix for DPI
            pix = page.get_pixmap(matrix=matrix)
            img_bytes = pix.tobytes("png")
            image_blob_name = f'images/{file_name}/{file_name}_{page_number + 1}.png'
            image_url = upload_blob(BUCKET_NAME, img_bytes, image_blob_name)
            image_urls.append(image_url)

    return image_urls


def convert_pdf_image(gcs_input_uri):
    # Step 1: Convert the PDF to images and upload them
    pdf_bytes, pdf_name = download_pdf_from_gcs(gcs_input_uri)
    base_name = os.path.splitext(pdf_name)[0]
    print("base_name----------------->", base_name)
    image_urls = pdf_to_images(pdf_bytes, base_name)  # Assuming pdf_to_images is defined
    return {"image_urls": image_urls, "pdf_name": pdf_name}


def batch_process(project_id, location, processor_id, gcs_input_uri, input_mime_type, processor_version_id, timeout):

    try:
        output_bucket = f"gs://{BUCKET_NAME}/{training_folder}/"
        with ThreadPoolExecutor() as executor:
            # Submit both tasks concurrently
            futures = [
                executor.submit(batch_process_documents, project_id, location, processor_id, gcs_input_uri,
                                input_mime_type, processor_version_id, output_bucket, timeout),
                executor.submit(convert_pdf_image, gcs_input_uri)
            ]

            # Wait for both tasks to finish and get their results
            batch_result = futures[0].result()  # Result from batch_process_documents
            pdf_data = futures[1].result()     # Result from convert_pdf_image

        # Fetch results from GCS output bucket using the batch result
        prefix = "/".join(batch_result.replace("gs://", "").split("/")[1:])
        bucket = storage_client.get_bucket(BUCKET_NAME)
        blobs = bucket.list_blobs(prefix=prefix)

        chunks = {}
        global_page_number = 1  # Track global page numbers across all blobs

        # Process JSON blobs
        for blob in blobs:
            if blob.name.endswith(".json"):
                content = blob.download_as_text()
                document = documentai.Document.from_json(content)

                for page in document.pages:
                    # Extract text using layout
                    page_text = []
                    for segment in page.layout.text_anchor.text_segments:
                        start = int(segment.start_index) if segment.start_index else 0
                        end = int(segment.end_index) if segment.end_index else len(document.text)
                        page_text.append(document.text[start:end])

                    # Combine all text segments for the page
                    chunks[global_page_number] = "".join(page_text)
                    global_page_number += 1
        print(len(chunks.values()))
        print(len(chunks.values()))
        # Step 2: Process text chunks with image URLs
        process_chunks_async(chunks, pdf_data["image_urls"],
                             pdf_data["pdf_name"])  # Assuming async chunk processing is defined
        # chunk_embed_insert(chunks, pdf_data["image_urls"],
        #                      pdf_data["pdf_name"])  # Assuming async chunk processing is defined
        return {"chunks": chunks, "image_urls": pdf_data["image_urls"]}

    except Exception as e:
        print(e)
        return (e)


