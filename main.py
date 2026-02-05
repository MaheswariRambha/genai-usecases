
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import uvicorn
from pydantic import BaseModel
import os
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse,HTMLResponse

from controllers.chat_file import generate_embeddings_for_question, similar_search_with_filetype, process_similar_data
from controllers.delete_file import delete_from_qdrant, delete_folder_gcs_bucket
from controllers.list_files import list_pdf_files
from controllers.upload_file import upload_to_gcs, batch_process

project_id = os.environ["PROJECT_ID"]
location = os.environ["LOCATION"] # Location of the processor (e.g., "us" or "eu")
processor_id = os.environ["PROCESSOR_ID"]
input_mime_type = os.environ["INPUT_MIME_TYPE"]  # MIME type of input file
processor_version_id = os.environ["PROCESSOR_VERSION_ID"]  # Optional processor version
timeout = 3600  # Timeout in seconds for batch processing
BUCKET_NAME = os.environ["BUCKET_NAME"]

load_dotenv()
app = FastAPI()

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"key.json"
app.mount("/assets", StaticFiles(directory="dist/assets"), name="assets")


class chat_prompt(BaseModel):
    pdf_name: str
    query: str
    model: str


class PDFResponse(BaseModel):
    chunks: dict


class filename(BaseModel):
    filename: str


@app.post("/api/upload_file")
async def upload_pdf_file(file: UploadFile = File(...)):
    try:
        """
        Uploads a PDF, processes text and images, and inserts data into Qdrant.
        """
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

        gcs_input_uri = upload_to_gcs(BUCKET_NAME, file)
        result = batch_process(
            project_id,
            location,
            processor_id,
            gcs_input_uri,
            input_mime_type,
            processor_version_id,
            timeout
        )

        return {"file_name": file.filename}
    except Exception as e:
        return {"file_name": e}


@app.get("/api/get_files_from_gcs")
async def get_all_files():
    """
       Endpoint to list all PDF files in the GCS bucket.
       """
    pdf_files = list_pdf_files(BUCKET_NAME)
    return {"pdf_files": pdf_files}
    pass


@app.post("/api/chat")
async def chat_pdf(data: chat_prompt):
    pdf_name = data.pdf_name
    query = data.query

    model_name = data.model

    # embeddings = generate_embeddings_for_question(query)
    similar_result = similar_search_with_filetype(query, pdf_name)

    main_answer = process_similar_data(similar_result, query, model_name)
    return main_answer


@app.post("/api/delete_file")
async def delete_file(data: filename):
    file_name = data.filename
    upload_folder = os.environ["UPLOAD_FOLDER"]
    training_folder = os.environ["TRAINING_FOLDER"]
    images_folder = os.environ["IMAGES_FOLDER"]
    folder_names = [upload_folder, training_folder, images_folder]
    qdrant_result = delete_from_qdrant(file_name)
    print(qdrant_result)
    result = await delete_folder_gcs_bucket(folder_names, file_name)
    return {"result": result}


# # # Endpoint to serve the UI
@app.get("/{path:path}")
async def serve_ui(request: Request, path: str):
    return FileResponse("dist/index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)