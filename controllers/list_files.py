from fastapi import HTTPException
from google.cloud import storage


def list_pdf_files(bucket_name: str) -> list:
    """
    Lists all PDF files in the specified GCS bucket.
    """
    try:
        # Initialize GCP client
        client = storage.Client()
        bucket = client.bucket(bucket_name)

        # Retrieve all blobs (files) in the bucket
        blobs = bucket.list_blobs()

        # Filter PDF files
        # pdf_files = [blob.name for blob in blobs if blob.name.endswith(".pdf")]
        pdf_files = [blob.name.split("/")[-1] for blob in blobs if blob.name.endswith(".pdf")]

        return pdf_files
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list PDF files: {str(e)}")