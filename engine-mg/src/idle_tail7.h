#pragma once
#include <cstddef>

// First-fit in monotonically increasing banks. A copy never straddles banks.
struct TriadTail7 {
    std::size_t count, capacity, bank=0, offset=0, next=0;
    bool reserve(std::size_t rows){
        if(!rows || rows>capacity || bank>=count)return false;
        if(rows>capacity-next){++bank;next=0;}
        if(bank>=count)return false;
        offset=next;next+=rows;
        return true;
    }
};
