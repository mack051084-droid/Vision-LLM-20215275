#!/usr/bin/python

print("hello World")

name = "철수"
age = 20
height = 178.31754081

print(f"이름: {type(name)}, 나이: {type(age)}, 키: {type(height)}")
print()
print("이름:", name, end=", ")
print("나이: " + str(age) + "세", end=", ")
print(f"키(m): {height/100:.2f}m", end=", ")
print(f"키(cm):", str(height)[0:5] + "cm", end="\n\n")
print("성인 여부:", age > 19)
