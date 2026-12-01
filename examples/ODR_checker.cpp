#include "ODR_TU_1.h"
#include "ODR_TU_2.h"

#include <iostream>

int main ()
{
    std::cout << "TU_1 test - " + TU_1::TEST() << std::endl;
    std::cout << "TU_2 test - " + TU_2::TEST() << std::endl;
    std::cout << "sucessfully compiled both TUs" << std::endl;
    return 0;
}