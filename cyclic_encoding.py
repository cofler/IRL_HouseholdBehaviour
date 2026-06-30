# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 10:06:43 2025

@author: utente
"""
import numpy as np

def cyclic_encode(value):
    """
    Encode a value using sine and cosine transformations
    to preserve cyclic nature
    """
    value = int(value)
    sin_val = np.round(np.sin(2 * np.pi * value / 24),3)
    cos_val = np.round(np.cos(2 * np.pi * value / 24),3)
    return sin_val, cos_val