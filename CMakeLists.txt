cmake_minimum_required(VERSION 3.10)
project(ImageDiscrimination)

set(CMAKE_CXX_STANDARD 17)

#add_definitions(-D DEBUG_MODE)

file(GLOB SRC_FILES ${PROJECT_SOURCE_DIR}/src/*.cpp)
set(LIBRARIES_TO_LINK)

include_directories(/usr/local/include/opencv4)
include_directories(${PROJECT_SOURCE_DIR}/include)

link_directories(/usr/local/lib)

list(APPEND LIBRARIES_TO_LINK
        opencv_core
        opencv_imgcodecs
        opencv_imgproc
        opencv_features2d
        opencv_calib3d
        jsoncpp
        tinyxml2
)

get_property(INC_DIR_DISCRIMINATION_INFERENCE_LIST DIRECTORY PROPERTY INCLUDE_DIRECTORIES)
get_property(LIB_DIR_DISCRIMINATION_INFERENCE_LIST DIRECTORY PROPERTY LINK_DIRECTORIES)

set(DISCRIMINATION_INFERENCE_INC_DIR ${INC_DIR_DISCRIMINATION_INFERENCE_LIST} CACHE INTERNAL
        "ImageDiscrimination inc directories")
set(DISCRIMINATION_INFERENCE_LIB_DIR ${LIB_DIR_DISCRIMINATION_INFERENCE_LIST} CACHE INTERNAL
        "ImageDiscrimination lib directories")
set(DISCRIMINATION_INFERENCE_LIBS ${LIBRARIES_TO_LINK} CACHE INTERNAL
        "ImageDiscrimination lib files")
set(DISCRIMINATION_INFERENCE_SRC_FILES ${SRC_FILES} CACHE INTERNAL
        "ImageDiscrimination source files")

if(${CMAKE_SOURCE_DIR} STREQUAL ${CMAKE_CURRENT_SOURCE_DIR})

    link_directories(/code/CombineInference/lib)
    add_executable(ApiDemo applications/test_api.cpp)
    target_link_libraries(ApiDemo
            Engine_NARI
            Detector_NARI
            Discriminator_NARI
            ${LIBRARIES_TO_LINK}
    )

    # 读取子项目-模型推理项目EngineInference的相关变量。
    add_subdirectory(/code/EngineInference EngineInference)
    add_definitions(-D${INFERENCE_PLATFORM})
    include_directories(${ENGINE_INFERENCE_INC_DIR})
    link_directories(${ENGINE_INFERENCE_LIB_DIR})
    list(APPEND LIBRARIES_TO_LINK ${ENGINE_INFERENCE_LIBS})
    list(APPEND SRC_FILES ${ENGINE_INFERENCE_SRC_FILES})
    message(STATUS "[ImageDiscrimination] Project EngineInference INFERENCE_PLATFORM: ${INFERENCE_PLATFORM}")
    message(STATUS "[ImageDiscrimination] Project EngineInference INCLUDE_DIR: ${ENGINE_INFERENCE_INC_DIR}")
    message(STATUS "[ImageDiscrimination] Project EngineInference LIB_DIR: ${ENGINE_INFERENCE_LIB_DIR}")
    message(STATUS "[ImageDiscrimination] Project EngineInference LIB: ${ENGINE_INFERENCE_LIBS}")
    message(STATUS "[ImageDiscrimination] Project EngineInference SRC_LIST: ${ENGINE_INFERENCE_SRC_FILES}")

    # 读取子项目-目标检测项目DetectorInference的相关变量。
    add_subdirectory(/code/DetectorInference DetectorInference)
    include_directories(${DETECTOR_INFERENCE_INC_DIR})
    link_directories(${DETECTOR_INFERENCE_LIB_DIR})
    list(APPEND LIBRARIES_TO_LINK ${DETECTOR_INFERENCE_LIBS})
    list(APPEND SRC_FILES ${DETECTOR_INFERENCE_SRC_FILES})
    message(STATUS "[ImageDiscrimination] Project DetectorInference INCLUDE_DIR: ${DETECTOR_INFERENCE_INC_DIR}")
    message(STATUS "[ImageDiscrimination] Project DetectorInference LIB_DIR: ${DETECTOR_INFERENCE_LIB_DIR}")
    message(STATUS "[ImageDiscrimination] Project DetectorInference LIB: ${DETECTOR_INFERENCE_LIBS}")
    message(STATUS "[ImageDiscrimination] Project DetectorInference SRC_LIST: ${DETECTOR_INFERENCE_SRC_FILES}")

    add_executable(ImageDemo applications/test_siamese.cpp ${SRC_FILES})
    target_link_libraries(ImageDemo
            ${LIBRARIES_TO_LINK}
    )

    add_executable(Test_Merge applications/test_merge_box.cpp ${SRC_FILES})
    target_link_libraries(Test_Merge
            ${LIBRARIES_TO_LINK}
    )

    add_executable(Test_DL applications/test_dl_method.cpp ${SRC_FILES})
    target_link_libraries(Test_DL
            ${LIBRARIES_TO_LINK}
    )
endif()

set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)
