#include <iostream>
#include <fstream>
#include <cstdio>
#include <string>
#include "debug.h"

void SavePtrTxt(std::string filepath, uint8_t *out_data, int count)
{
    FILE *fp_blob = fopen(filepath.c_str(), "wb");
    if (!fp_blob) {
        fprintf(stderr, "Failed to open file for write: %s\n", filepath.c_str());
        return;
    }
    static char io_buf[1 << 20];
    setvbuf(fp_blob, io_buf, _IOFBF, sizeof(io_buf));
    for (int i = 0; i < count; i++)
    {
        fprintf(fp_blob, "%u\n", (unsigned)out_data[i]);
    }
    fclose(fp_blob);
}

void SavePtrTxt(std::string filepath, float *out_data, int count)
{
    FILE *fp_blob = fopen(filepath.c_str(), "wb");
    if (!fp_blob) {
        fprintf(stderr, "Failed to open file for write: %s\n", filepath.c_str());
        return;
    }
    static char io_buf[1 << 20];
    setvbuf(fp_blob, io_buf, _IOFBF, sizeof(io_buf));
    for (int i = 0; i < count; i++)
    {
        fprintf(fp_blob, "%.18e\n", out_data[i]);
    }
    fclose(fp_blob);
}

void SavePtrTxt(std::string filepath, int *out_data, int count)
{
    FILE *fp_blob = fopen(filepath.c_str(), "wb");
    if (!fp_blob) {
        fprintf(stderr, "Failed to open file for write: %s\n", filepath.c_str());
        return;
    }
    static char io_buf[1 << 20];
    setvbuf(fp_blob, io_buf, _IOFBF, sizeof(io_buf));
    for (int i = 0; i < count; i++)
    {
        fprintf(fp_blob, "%d\n", out_data[i]);
    }
    fclose(fp_blob);
}


void ReadPtrTxt(std::string filepath, float *out_data, int count)
{
    FILE *fp_blob = fopen(filepath.c_str(), "r");
    if (!fp_blob) {
        fprintf(stderr, "Failed to open file for read: %s\n", filepath.c_str());
        return;
    }
    for (int i = 0; i < count; i++)
    {
        if (fscanf(fp_blob, "%f\n", &out_data[i]) != 1) break;
    }
    fclose(fp_blob);
}

void ReadPtrTxt(std::string filepath, int *out_data, int count)
{
    FILE *fp_blob = fopen(filepath.c_str(), "r");
    if (!fp_blob) {
        fprintf(stderr, "Failed to open file for read: %s\n", filepath.c_str());
        return;
    }
    for (int i = 0; i < count; i++)
    {
        if (fscanf(fp_blob, "%d\n", &out_data[i]) != 1) break;
    }
    fclose(fp_blob);
}
