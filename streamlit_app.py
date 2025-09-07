import streamlit as st
import tiktoken
#from loguru import logger
import warnings  # warnings 모듈을 임포트합니다.

import torch

from langchain.chains import ConversationalRetrievalChain
from langchain_community.chat_models import ChatHuggingFace
from langchain_community.chat_models import ChatOpenAI
# from langchain_community.llms import Ollama
from langchain_ollama import OllamaLLM as Ollama
from langchain_community.document_loaders import PyPDFLoader, UnstructuredExcelLoader

from langchain_community.document_loaders import PyPDFLoader
#from langchain.document_loaders import Docx2txtLoader
#from langchain.document_loaders import UnstructuredPowerPointLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS

# from streamlit_chat import message
from langchain_community.callbacks.manager import get_openai_callback
from langchain_community.callbacks.manager import get_bedrock_anthropic_callback
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

# You may need to install the following libraries:
# pip install streamlit langchain tiktoken langchain-community langchain-huggingface faiss-cpu "unstructured[xlsx]" openpyxl
# pip install langchain-ollama

# openpyxl 경고 메시지를 무시합니다.
warnings.filterwarnings("ignore", category=UserWarning, module='openpyxl')

# Check if a CUDA-enabled GPU is available and set the device accordingly.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device={device}")
llm_model = ''

data_path = './data/'          # 데이터 파일 위치

def on_change_model():
    st.write('모델이 변경되었습니다! {}')

def main():
    st.set_page_config(
    page_title="DirChat",
    page_icon=":books:")
    vetorestore = None
    openai_api_key = "openai key"

    # st.title("_Private Data :red[QA Chat]_ :books:")
    st.write(":blue[BMCLAB] Data :red[QA Chat] :books:")

    # Initialize Streamlit session state variables
    if "conversation" not in st.session_state:
        st.session_state.conversation = None

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    # 사이드바 구성
    with st.sidebar:
        # uploaded_files =  st.file_uploader("Upload your file",type=['pdf','docx'],accept_multiple_files=True)
        # openai_api_key = st.text_input("OpenAI API Key", key="chatbot_api_key", type="password")
        st.write(":red[BMCLAB] 분석자료")

        # 콤보박스에 표시할 옵션 리스트
        model_options = ['gemma3:4b', 'gemma3n:e4b']

        # st.selectbox를 사용하여 콤보박스 생성
        selected_model = st.selectbox(
            '모델을 선택하세요:',
            model_options,
            # on_change=on_change_model,
            index=1)

        # 사용자가 선택한 옵션을 화면에 출력
        st.write('선택된 옵션:', selected_model)
        llm_model = selected_model

        # 명령어 버튼
        process_car = st.button("자동차 고도제한")
        process_humanoid = st.button("휴머노이드")
        process_shadow = st.button("셰도우 AI")
        process_5G = st.button("실내 5G 시장")
        # process_acrm = st.button("장리처리내역")
        process_acrm_excel = st.button("장리처리내역")
        process_acrm_work_1_month = st.button("장리처리내역(1개월)\n 31분")
        process_acrm_term_1_month = st.button("기간별장애내역(1개월)\n 27,783건\n 4분20초")

    # process 키가 눌렸을 때의 처리
    if process_car:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "sample.pdf")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    # 휴머노이드 키가 눌렸을 때의 처리
    if process_humanoid:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "2025-04-09 미국 휴머노이드 로봇 시장, 2029년까지 연평균 45.7% 성장 _ CIO.pdf")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    # 셰도우 AI 키가 눌렸을 때의 처리
    if process_shadow:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "2025-04-18 ‘30배나 늘었지만…’ 셰도우 AI가 초래하는 데이터 리스크 현실 _ CIO.pdf")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    # 실내 5G 시장 성장 키가 눌렸을 때의 처리
    if process_5G:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "2025-04-21 실내 5G 시장, 2030년까지 연평균 22.1%씩 성장··· 생성형 AI도 성장 요인 _ CIO.pdf")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    # 장애처리내역 키가 눌렸을 때의 처리
    # if process_acrm:
    #     if False:
    #         if not openai_api_key:
    #             st.info("Please add your OpenAI API key to continue.")
    #             st.stop()
    #     #files_text = get_text(uploaded_files)
    #     text_chunks = get_text_chunks(data_path + "기간별 장애처리 보고서-20250904.pdf")
    #     vetorestore = get_vectorstore(text_chunks)

    #     st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

    #     st.session_state.processComplete = True

    # 장애처리내역(EXCEL) 키가 눌렸을 때의 처리
    if process_acrm_excel:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "기간별 장애처리 보고서-20250904.xlsx")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    if 'messages' not in st.session_state:
        st.session_state['messages'] = [
            {"role": "assistant", "content": "안녕하세요! 주어진 문서에 대해 궁금하신 것이 있으면 언제든 물어봐주세요!"}
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    history = StreamlitChatMessageHistory(key="chat_messages")

    # 장애처리내역(1개월) 키가 눌렸을 때의 처리
    if process_acrm_work_1_month:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "기간별 장애처리 보고서-20250906(1개월).xlsx")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    # 기간별 장애 보고서(1개월) 키가 눌렸을 때의 처리
    if process_acrm_term_1_month:
        if False:
            if not openai_api_key:
                st.info("Please add your OpenAI API key to continue.")
                st.stop()
        #files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(data_path + "기간별 장애 보고서-20250906(1개월).xlsx")
        vetorestore = get_vectorstore(text_chunks)

        st.session_state.conversation = get_conversation_chain(vetorestore, openai_api_key)

        st.session_state.processComplete = True

    # 프럼프트 표시
    if 'messages' not in st.session_state:
        st.session_state['messages'] = [
            {"role": "assistant", "content": "안녕하세요! 주어진 문서에 대해 궁금하신 것이 있으면 언제든 물어봐주세요!"}
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    history = StreamlitChatMessageHistory(key="chat_messages")

    # Chat logic
    if query := st.chat_input("질문을 입력해주세요."):
        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            chain = st.session_state.conversation

            with st.spinner("Thinking..."):
                result = chain({"question": query})
                st.info("Thinking...")
                # with get_openai_callback() as cb:
                #     st.session_state.chat_history = result['chat_history']
                with get_bedrock_anthropic_callback() as cb:
                    st.session_state.chat_history = result['chat_history']
                response = result['answer']
                source_documents = result['source_documents']

                st.markdown(response)
                #with st.expander("참고 문서 확인"):
                    #st.markdown(source_documents[0].metadata['source'], help = source_documents[0].page_content)
                    #st.markdown(source_documents[1].metadata['source'], help = source_documents[1].page_content)
                    #st.markdown(source_documents[2].metadata['source'], help = source_documents[2].page_content)



# Add assistant message to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

# 파일 종류별로 읽어서 chunk 단위로 나눈다.
# A single function to load and chunk text from different file types
def get_text_chunks(doc_path):
    """
    Loads a document from a given path and splits it into chunks.
    Supports PDF and Excel file types.
    """
    if doc_path.lower().endswith('.pdf'):
        loader = PyPDFLoader(doc_path)
    elif doc_path.lower().endswith('.xlsx'):
        loader = UnstructuredExcelLoader(doc_path)
    else:
        st.error(f"Unsupported file type: {doc_path}")
        return []

    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

# chunk 데이터를 벡터스토어에 저장(embedding)한다.
def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        # model_kwargs={'device': 'cpu'},
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )
    vectordb = FAISS.from_documents(text_chunks, embeddings)
    return vectordb

# chunk 데이터를 벡터스토어에 저장(embedding)한다.
def add_vectorstore(text_chunks, vetorestore):
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        # model_kwargs={'device': 'cpu'},
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
        )
    vectordb = FAISS.from_documents(text_chunks, embeddings)
    vectordb.add_embeddings(vetorestore)
    return vectordb

def get_conversation_chain(vetorestore, openai_api_key):
    # llm = ChatOpenAI(openai_api_key=openai_api_key, model_name = 'gpt-4o-mini',temperature=0)
    # llm = Ollama(model="llama3.3")
    # llm = Ollama(model="gemma3:1b")
    # llm = ChatHuggingFace(model_name="google/flan-t5-xxl", temperature=0.1, max_length=512, model_kwargs={"device": "cuda:0"})

    # llm = Ollama(model="gemma3:4b")
    llm = Ollama(model="gemma3n:e4b")

    print(f"LLM model={llm_model}")
    # llm = Ollama(model=llm_model)

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        chain_type="stuff",
        retriever=vetorestore.as_retriever(search_type='mmr', verbose=True),
        memory=ConversationBufferMemory(memory_key='chat_history', return_messages=True, output_key='answer'),
        get_chat_history=lambda h: h,
        return_source_documents=True,
        verbose=True
    )
    return conversation_chain


if __name__ == '__main__':
    main()
