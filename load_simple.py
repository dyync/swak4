import gradio as gr
from transformers import pipeline

with gr.Blocks() as demo:
    input_text_pipeline_tag = gr.Textbox(label="pipeline tag")
    input_text_model_id = gr.Textbox(label="model id")
    btn = gr.Button("change model")


    @gr.render(inputs=[input_text_pipeline_tag, input_text_model_id], triggers=[btn.click])
    def show_split(text_pipeline, text_model):
        if len(text_model) == 0:
            gr.Markdown("## No Input Provided")
        else:
            gr.Interface.from_pipeline(pipeline(text_pipeline, model=text_model))

demo.launch(server_name="0.0.0.0", server_port=8888)