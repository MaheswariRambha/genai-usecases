from google.cloud import storage
from google.cloud import bigquery
import asyncio
import os
from dotenv import load_dotenv
load_dotenv()

BUCKET_NAME = os.environ["BUCKET_NAME"]
dataset_id = os.environ["DATASET_ID"]
table_id = os.environ["TABLE_ID"]

bigquery_client = bigquery.Client()


def delete_from_qdrant(file_name):
    try:
        # Construct the full table ID
        table_ref = f"{dataset_id}.{table_id}"

        # SQL query to delete records based on the file name
        sql_query = f"""
                DELETE FROM `{table_ref}`
                WHERE file_name = @filename
            """

        # Set up query parameters (to safely inject the filename)
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("filename", "STRING", file_name)
            ]
        )

        # Run the query
        query_job = bigquery_client.query(sql_query, job_config=job_config)

        # Wait for the query to finish
        query_job.result()  # This will raise an exception if the query fails

        return f"Records with file_name = {file_name} have been deleted from the table {table_id}."

    except Exception as e:
        print(f"Error deleting data from Qdrant collection: {e}")


# Asynchronous function to delete a blob
async def delete_blob_async(blob):
    """Delete a single blob asynchronously."""
    await asyncio.to_thread(blob.delete)


# Asynchronous function to delete files from multiple folders
async def delete_folder_gcs_bucket(folder_names, file_name):
    """Delete files from multiple folders in a GCS bucket."""
    try:
        # Initialize GCS client and bucket
        storage_client = storage.Client()
        bucket = storage_client.get_bucket(BUCKET_NAME)  # Replace with your bucket name

        # Validate the file extension
        if not file_name.endswith(('.png', '.pdf', '.json')):
            return "File name does not have the required extension."

        filename = file_name.rsplit('.', 1)[0]  # Remove file extension

        # Collect all tasks for deleting blobs across folders
        tasks = []
        for folder_name in folder_names:
            # List all blobs in the folder
            blobs = bucket.list_blobs(prefix=folder_name)

            # Filter blobs matching the filename
            blobs_to_delete = [blob for blob in blobs if filename in blob.name]

            if blobs_to_delete:
                # Create deletion tasks for this folder
                tasks.extend(delete_blob_async(blob) for blob in blobs_to_delete)

        if not tasks:
            return f"No files matching '{filename}' found in the specified folders."

        # Run all deletion tasks concurrently
        await asyncio.gather(*tasks)

        return "Deletion successful"

    except Exception as e:
        print(f"Error: {e}")
        return f"Error: {e}"