import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.image_uris import retrieve
import os

region = "us-east-1"
role = "arn:aws:iam::865509656565:role/SageMakerExecutionRole"
bucket = "rukshan-sagemaker"
prefix = "polymer-tg"

data_dir = f"s3://{bucket}/{prefix}/data"
#code_dir = f"s3://{bucket}/{prefix}/code"
infer_dir = f"s3://{bucket}/{prefix}/inference"
artifact_dir = f"s3://{bucket}/{prefix}/artifacts"

instance_type = "ml.m5.large"

session = PipelineSession()

# Preprocessing Step 

script_processor = ScriptProcessor(
    image_uri=retrieve(framework="sklearn", region=region, version="1.2-1", py_version="py3", instance_type=instance_type),
    command=["python3"],
    instance_type=instance_type,
    instance_count=1,
    role=role,
    sagemaker_session=session
)   

preprocess_step_args = script_processor.run(
    
    code=os.path.join("source", "preprocessing.py"),
    arguments=["--data_file", "TgSS_enriched_cleaned.csv"],
    inputs=[
        ProcessingInput(
            input_name="input",
            source=f"{data_dir}/raw/",
            destination="/opt/ml/processing/input/raw/"
        )

    ],
    outputs=[
        ProcessingOutput(
            output_name="train",
            source="/opt/ml/processing/output/train/",
            destination=f"{data_dir}/train/"
        ),
        ProcessingOutput(
            output_name="validation",
            source="/opt/ml/processing/output/validation/",
            destination=f"{data_dir}/validation/"
        ),
        ProcessingOutput(
            output_name="infer",
            source="/opt/ml/processing/inference/input/",
            destination=f"{infer_dir}/input/"
        )
    ],
)

preprocess_step = ProcessingStep(
    name="DataPreprocessing",
    step_args=preprocess_step_args
)

# Training Step

est = SKLearn(
    entry_point="train.py",
    source_dir="source",
    role=role,
    instance_type=instance_type,
    framework_version="1.2-1",
    py_version="py3",
    use_spot_instances=True,
    max_run=3600,
    max_wait=7200,   
    output_path=artifact_dir,
    sagemaker_session=session,
    hyperparameters={
        "n-estimators": 600,
        "max-depth": 8,
        "learning-rate": 0.01,
        "random-state": 42,
        "use-scaler": True
    })
train_step = TrainingStep(

    name="ModelTraining",
    estimator=est,
    inputs={
        "train": f"{data_dir}/train/",
        "validation": f"{data_dir}/validation/"
    }
)

# Inference step

infer_processor = ScriptProcessor(
    image_uri=retrieve(framework="sklearn", region=region, version="1.2-1", py_version="py3", instance_type=instance_type),
    command=["python3"],
    instance_type=instance_type,
    instance_count=1,
    role=role,
    sagemaker_session=session
)

inference_step_args = infer_processor.run(
    
    code=os.path.join("source", "batch_inference.py"),
    arguments=["--infer_file", "infer.csv"],

    inputs=[
        ProcessingInput(
            source=train_step.properties.ModelArtifacts.S3ModelArtifacts,
            destination="/opt/ml/processing/model",
        ),
        ProcessingInput(
            source=f"{infer_dir}/input/",
            destination="/opt/ml/processing/inference/input",
        )
    ],
    outputs=[
        ProcessingOutput(
            source="/opt/ml/processing/output",
            destination=f"{infer_dir}/output/",
        ),
    ],
)

inference_step = ProcessingStep(
    name="BatchInferenceStep",
    step_args=inference_step_args
)

# Define Pipeline
pipeline = Pipeline(
    name="PolymerTgPipeline",
    steps=[preprocess_step, train_step, inference_step],
    sagemaker_session=session
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print(f"Pipeline execution started with execution ARN: {execution.arn}")