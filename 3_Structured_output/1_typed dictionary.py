from typing import TypedDict

class Person(TypedDict):
    name: str
    age: int

new_person: Person={'name':"Deep", 'age':30}

print(new_person)