#include "Profiler.hpp"
#include "Depthwise_Conv2d.hpp"

void depthwise_conv2d_forward(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    int kernel_height,
    int kernel_width,
    int stride_height,
    int stride_width,
    int padding_height,
    int padding_width,
    bool use_bias
)
{
    SCOPED_TIMER("Depthwise Conv2D", std::string("batch_size=") + std::to_string(batch_size) + ", " + std::string("channels=") + std::to_string(channels) + ", " + std::string("input_height=") + std::to_string(input_height) + ", " + std::string("input_width=") + std::to_string(input_width) + ", " + std::string("output_height=") + std::to_string(output_height) + ", " + std::string("output_width=") + std::to_string(output_width) + ", " + std::string("kernel_height=") + std::to_string(kernel_height) + ", " + std::string("kernel_width=") + std::to_string(kernel_width) + ", " + std::string("stride_height=") + std::to_string(stride_height) + ", " + std::string("stride_width=") + std::to_string(stride_width) + ", " + std::string("padding_height=") + std::to_string(padding_height) + ", " + std::string("padding_width=") + std::to_string(padding_width));

    #pragma omp parallel for collapse(2) schedule(static)
    for (
        int batch_index = 0;
        batch_index < batch_size;
        batch_index++
    ) {
        for (
            int channel = 0;
            channel < channels;
            channel++
        ) {
            for (
                int output_row = 0;
                output_row < output_height;
                output_row++
            ) {
                for (
                    int output_column = 0;
                    output_column < output_width;
                    output_column++
                ) {
                    float accumulated_value = 0.0f;

                    if (use_bias) {
                        accumulated_value = bias[channel];
                    }

                    for (
                        int kernel_row = 0;
                        kernel_row < kernel_height;
                        kernel_row++
                    ) {
                        const int input_row =
                            output_row * stride_height
                            + kernel_row
                            - padding_height;

                        for (
                            int kernel_column = 0;
                            kernel_column < kernel_width;
                            kernel_column++
                        ) {
                            const int input_column =
                                output_column * stride_width
                                + kernel_column
                                - padding_width;

                            if (
                                input_row >= 0
                                && input_row < input_height
                                && input_column >= 0
                                && input_column < input_width
                            ) {
                                const int input_position =
                                    (
                                        (
                                            batch_index
                                            * channels
                                            + channel
                                        )
                                        * input_height
                                        + input_row
                                    )
                                    * input_width
                                    + input_column;

                                const int weight_position =
                                    (
                                        channel
                                        * kernel_height
                                        + kernel_row
                                    )
                                    * kernel_width
                                    + kernel_column;

                                const float input_value =
                                    input[input_position];

                                const float weight_value =
                                    weight[weight_position];

                                accumulated_value +=
                                    input_value * weight_value;
                            }
                        }
                    }

                    const int output_position =
                        (
                            (
                                batch_index
                                * channels
                                + channel
                            )
                            * output_height
                            + output_row
                        )
                        * output_width
                        + output_column;

                    output[output_position] =
                        accumulated_value;
                }
            }
        }
    }
}