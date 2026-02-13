//
// Created by ZhangQuan on 2024/5/6.
//

#include "dl_method.h"


int main()
{
    Discrimination_SIAMESE *discriminator;
    discriminator = new Discrimination_SIAMESE;

    discriminator->test_merge_box();

    delete discriminator;
    discriminator = nullptr;
}
